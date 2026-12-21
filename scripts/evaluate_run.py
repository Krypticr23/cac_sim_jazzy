#!/usr/bin/env python3
"""
REFEREE for an autonomy run on an arena variation: scores it against the ground
truth the rover never sees (layout.json, /ground_truth/pose, Gazebo's cube poses).

    python3 scripts/evaluate_run.py --run-dir /tmp/cac_runs/random_3
    (autonomy.launch.py evaluate:=true starts it alongside the run)

Samples at 5 Hz (sim time), from the start of /mission/status until the mission
reports DONE / FAILED or --time-limit + 30 s passes, then writes
<run-dir>/result.json:

  cycles          cycles the mission reported done; berm_cubes, berm_cm3 inside
                  the 1.25 x 0.9 m target at the end, resting, not on the rover
  rule events     wall: footprint past the arena's edge (the world has no walls:
                  this is where the rover would have hit one, 50 pts each)
                  boulder: footprint within a boulder's radius (contact)
                  crater: a WHEEL centre inside a crater's rim (30 pts per crossing)
                  each counted per ENTRY (contiguous samples are one event)
  localisation    TF arena -> base_footprint against ground truth: mean, p95, max
                  error, and the yaw error; 'unanchored_s' while there was no TF
  points          a rough rulebook tally: 450 for one autonomous cycle, 600 for
                  two or more, minus the penalties above (berm quality not scored)
"""

import argparse
import json
import math
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A        # noqa: E402
import loader_mission as L      # noqa: E402

WHEELS = [(0.1457, 0.2087), (0.1457, -0.2177), (-0.1543, 0.2087), (-0.1543, -0.2177)]
BODY = (0.50, -0.25, 0.27)       # front, rear, half-width from base_footprint (arm folded)
CUBE_CM3 = 1000                  # spawn_cubes --size 0.10; arm:=servo uses 0.05
# arm:=servo: the arm is a box on the FRONT RIGHT only (bot_arm FK, carry/stow x 0.13..0.444,
# lift x -0.02..0.24, all y -0.36..-0.06), so it is its own box, not a wider body: one
# symmetric 0.37 half-width put the REAR corners 0.10 m out too and scored two boulder
# contacts the rover never made (2026-12-20, random 3, backing off the berm). Counted only
# while the arm is OUT: tucked (arm_yaw > 110 deg, the driving pose) it is inside the
# chassis width. (front, rear, y_min, y_max)
EXTRA = []
ARM = {'out': True}           # from /joint_states; out until told otherwise
# drive_only:=true runs have no arm: the front is the chassis nose (launch arg nose,
# 0.24 = the arm-pivot lugs). Scored with the folded arm's 0.50 they showed contacts
# the arm-free body never made (2026-12-19, random 42: nose 16 cm off the boulder).
GRADE_TOL = 0.03


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def to_body(pose, px, py):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return c * (px - x) + s * (py - y), -s * (px - x) + c * (py - y)


def body_dist(pose, px, py):
    """Distance from point (arena) to the rover's body rectangle (and EXTRA boxes); 0 inside."""
    bx, by = to_body(pose, px, py)
    dx = max(BODY[1] - bx, 0.0, bx - BODY[0])
    dy = max(abs(by) - BODY[2], 0.0)
    d = math.hypot(dx, dy)
    for f, r, y0, y1 in (EXTRA if ARM['out'] else []):
        d = min(d, math.hypot(max(r - bx, 0.0, bx - f), max(y0 - by, 0.0, by - y1)))
    return d


def corners(pose):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    pts = [(BODY[0], BODY[2]), (BODY[0], -BODY[2]), (BODY[1], BODY[2]), (BODY[1], -BODY[2])]
    for f, r, y0, y1 in (EXTRA if ARM['out'] else []):
        pts += [(f, y0), (f, y1), (r, y0), (r, y1)]
    return [(x + c * fx - s * fy, y + s * fx + c * fy) for fx, fy in pts]


class Referee(Node):
    def __init__(self, layout):
        super().__init__('referee')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.lay = layout
        self.gt = None
        self.status = {}
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.create_subscription(TFMessage, '/ground_truth/pose', self.on_gt, 10)
        self.create_subscription(String, '/mission/status', self.on_status, 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        self.samples = []
        self.active = {'wall': False, 'boulder': {}, 'crater': {}}
        self.counts = {'wall': 0, 'boulder': 0, 'crater': 0}
        self.event_log = []
        self.unanchored = 0
        self.t_first = None
        self.trace, self.last_trace = [], -1.0
        self.create_timer(0.2, self.sample)

    def on_gt(self, m):
        for t in m.transforms:
            if t.child_frame_id == 'cac_rover':
                ax, ay = A.to_arena(t.transform.translation.x, t.transform.translation.y)
                self.gt = (ax, ay, yaw_q(t.transform.rotation))

    def on_js(self, m):
        if 'arm_yaw' in m.name:
            ARM['out'] = m.position[m.name.index('arm_yaw')] < math.radians(110)

    def on_status(self, m):
        self.status = json.loads(m.data)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def edge(self, key, sub, on, text):
        d = self.active[key] if sub is None else self.active[key].setdefault(sub, False)
        if on and not d:
            self.counts[key] += 1
            self.event_log.append([round(self.now() - (self.t_first or self.now()), 1), key, text])
        if sub is None:
            self.active[key] = on
        else:
            self.active[key][sub] = on

    def sample(self):
        if self.gt is None or self.now() == 0:
            return
        if self.t_first is None:
            self.t_first = self.now()
        g = self.gt
        # rule events
        out = any(not (0 <= cx <= A.ARENA_X and 0 <= cy <= A.ARENA_Y) for cx, cy in corners(g))
        self.edge('wall', None, out, f'footprint past the arena edge at ({g[0]:.2f}, {g[1]:.2f})')
        for k, b in enumerate(self.lay['boulders']):
            self.edge('boulder', k, body_dist(g, b['x'], b['y']) < b['r'] - 0.02,
                      f'boulder {k} at ({b["x"]:.2f}, {b["y"]:.2f})')
        c, s = math.cos(g[2]), math.sin(g[2])
        wheels = [(g[0] + c * fx - s * fy, g[1] + s * fx + c * fy) for fx, fy in WHEELS]
        for k, cr in enumerate(self.lay['craters']):
            inside = any(math.hypot(wx - cr['x'], wy - cr['y']) < cr['r'] * 0.85 for wx, wy in wheels)
            self.edge('crater', k, inside, f'crater {k} at ({cr["x"]:.2f}, {cr["y"]:.2f})')
        # localisation
        try:
            t = self.tf.lookup_transform('arena', 'base_footprint', Time()).transform
            est = (t.translation.x, t.translation.y, yaw_q(t.rotation))
            self.samples.append((self.now() - self.t_first, math.hypot(est[0] - g[0], est[1] - g[1]),
                                 abs(wrap(est[2] - g[2]))))
        except TransformException:
            self.unanchored += 0.2
            est = None
        # 1 Hz trace for diagnosis: when did the estimate leave the truth, and doing what
        if self.now() - self.last_trace >= 1.0:
            self.last_trace = self.now()
            self.trace.append([round(self.now() - self.t_first, 1), *(round(v, 3) for v in g),
                               *((round(v, 3) for v in est) if est else ('', '', '')),
                               self.status.get('state', '')])


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--time-limit', type=float, default=600.0)
    ap.add_argument('--grace', type=float, default=30.0)
    a, _ = ap.parse_known_args()
    layout = json.load(open(os.path.join(a.run_dir, 'layout.json')))
    global BODY
    try:
        la = json.load(open(os.path.join(a.run_dir, 'launch_args.json')))
    except (OSError, ValueError):
        la = {}
    if str(la.get('drive_only', 'false')).lower() == 'true':
        BODY = (float(la.get('nose', 0.24)), BODY[1], BODY[2])
        print(f'evaluate_run: drive-only body, front {BODY[0]:.2f} m', flush=True)
    global CUBE_CM3
    if la.get('arm') == 'servo':
        # chassis + the arm's box on the front right (see EXTRA); its pile is 5 cm cubes
        BODY, CUBE_CM3 = (0.26, BODY[1], BODY[2]), 125
        EXTRA.append((0.46, -0.05, -0.37, -0.05))
        print('evaluate_run: servo-arm body: chassis front 0.26, half-width 0.27, + arm box '
              'x -0.05..0.46 y -0.37..-0.05 while the arm is out (not tucked); 125 cm3 cubes', flush=True)
    L.use_model('cac_bot', 'front')
    rclpy.init()
    n = Referee(layout)
    t_mission = None
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.1)
        st = n.status.get('state')
        if st and t_mission is None:
            t_mission = n.now()
        if st in ('DONE', 'FAILED'):
            break
        if t_mission is not None and n.now() - t_mission > a.time_limit + a.grace:
            break
    # settle, then the berm
    end = n.now() + 3.0
    while n.now() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    rover, cubes = L.read_world()
    grade = 0.356
    berm = 0
    for c in cubes.values():
        ax, ay = A.to_arena(c[0], c[1])
        if A.inside(A.BERM_TARGET, ax, ay) and c[2] > grade - GRADE_TOL and not (rover and L.on_rover(rover, c)):
            berm += 1
    in_hopper = sum(1 for c in cubes.values() if rover and L.in_hopper(rover, c))
    errs = [e for _, e, _ in n.samples]
    yerrs = [math.degrees(y) for _, _, y in n.samples]
    events = n.status.get('events', [])
    cycles = n.status.get('cycles_done', 0)
    pen = 50 * n.counts['wall'] + 30 * n.counts['crater'] + 30 * n.counts['boulder']
    res = {
        'preset': layout['preset'], 'seed': layout['seed'],
        'final_state': n.status.get('state'), 'mission_time_s': n.status.get('t'),
        'cycles': cycles, 'berm_cubes': berm, 'berm_cm3': berm * CUBE_CM3, 'cubes_in_hopper': in_hopper,
        'wall_events': n.counts['wall'], 'boulder_events': n.counts['boulder'],
        'crater_events': n.counts['crater'], 'rule_events': n.event_log,
        'loc_err_mean': round(sum(errs) / len(errs), 3) if errs else None,
        'loc_err_p95': round(pct(errs, 0.95), 3) if errs else None,
        'loc_err_max': round(max(errs), 3) if errs else None,
        'yaw_err_p95_deg': round(pct(yerrs, 0.95), 1) if yerrs else None,
        'unanchored_s': round(n.unanchored, 1),
        'points_rough': (600 if cycles >= 2 else 450 if cycles == 1 else 0) - pen,
        'mission_events': events,
    }
    with open(os.path.join(a.run_dir, 'trace.csv'), 'w') as f:
        f.write('t,gt_x,gt_y,gt_yaw,est_x,est_y,est_yaw,state\n')
        f.writelines(','.join(map(str, r)) + '\n' for r in n.trace)
    json.dump(res, open(os.path.join(a.run_dir, 'result.json'), 'w'), indent=1)
    n.get_logger().info('RESULT ' + json.dumps({k: v for k, v in res.items()
                                                if k not in ('mission_events', 'rule_events')}))
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
