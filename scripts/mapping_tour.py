#!/usr/bin/env python3
"""
Drive a coverage tour of the arena off ground truth, to collect mapping data.

    python3 scripts/mapping_tour.py                 # full tour
    python3 scripts/mapping_tour.py --dry-run       # print the clearance table only
    python3 scripts/mapping_tour.py --unstick       # just back away from an obstacle

EVALUATION HARNESS, NOT AUTONOMY. This servos on /ground_truth/pose, which does
not exist at competition. Its job is to put the rover through the arena so
RTAB-Map has something real to map, and to log a ground-truth track a map can
later be scored against. marker_mission.py is the one that has to work without
ground truth.

WHY CLOSED LOOP ON POSE. Measured on this rover, wheel odometry over-reports
yaw by ~3.6x, so any open-loop heading plan walks off within two turns. Every
heading here is recomputed from ground truth each tick.

TURN-IN-PLACE IS NOT IN PLACE. Measured 2026-09-18 on the first tour attempt:
commanding angular.z 1.5 with zero linear delivered 0.484 rad/s of yaw (32% of
command) AND translated the chassis 0.273 m over a 133 deg turn. That drift is
what wrecked the first attempt - it put the rover 0.286 m off the planned line
before it had driven anywhere, and from the displaced position the leg to the
north-west grazed boulder_1 at 0.64 m against the 0.73 m it needs. Two
consequences, both handled below:

  - Route order matters. The opening turn must face AWAY from the nearest
    obstacle, because that turn is where the drift happens. The tour therefore
    goes south-west first and works up the west side, instead of setting off
    diagonally past boulder_1.
  - Planned clearance is not enough on its own. Every drive tick adds a
    repulsive yaw bias from any obstacle inside REPEL_RANGE, so drift curves
    the rover away instead of walking it into the guard radius.

ROUTE GEOMETRY. The rover is 0.43 m half-width driving straight and sweeps a
0.675 m circumscribed radius turning in place, which closes most of the middle
of this arena:

  - boulder_2 (4.10, 3.05) to support_column (4.50, 2.50) is 0.68 m apart
    against 1.46 m needed. BLOCKED.
  - boulder_3 (4.55, 0.85) to the south edge leaves 0.65 m of free span, but
    the centreline would have to be both >=0.58 m off the edge and <=0.10 m
    from the boulder. BLOCKED.
  - North of boulder_1 (2.60, 3.60) the centreline window is [4.33, 4.42],
    0.09 m wide. Treated as BLOCKED, so the north lane is a dead end west of
    boulder_2 and the west side is reachable only from the south.
  - boulder_3 to support_column is 1.65 m apart against 1.43 m needed, a
    0.22 m slack lane centred on y = 1.71. This is the ONLY west-east
    connection. Thread it straight; there is no room to turn inside it
    (turning needs y <= 1.60 off the column and y >= 1.83 off the boulder,
    which contradict). Its west turn point is pulled back to (3.40, 1.60)
    rather than sitting on the lane centre, because the marker_4 stand at
    (3.70, 2.43) leaves only 0.73 m there against the 0.81 m a turn needs.
    That stand is part of the route_markers prop, so the offset is only
    needed while sim.launch.py runs with route_markers:=true.

The tour works the west side, threads the needle east, loops the open east
half, touches the north lane as far west as boulder_2, then retraces the
needle home. The retrace is deliberate: revisiting a corridor on the same
heading is the easiest loop closure RTAB-Map will get, and the tour ends back
on the start pose for one more.

Every leg is checked against every obstacle at startup and the run refuses to
start if any leg is tighter than the straight-line margin. Re-run --dry-run
after any change to the layout or the terrain seed.
"""

import argparse
import csv
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

# ---- geometry ---------------------------------------------------------------
HALF_WIDTH = 0.43        # track/2 + wheel_w/2; the wheels stick out past the body
CIRCUMSCRIBED = 0.675    # sqrt((wheelbase/2 + wheel_r)^2 + HALF_WIDTH^2)
# --model cac_bot (urdf/cac_bot.urdf.xacro): wheels out to y -0.258, and the
# farthest point from base_footprint is the stowed bucket tip, (0.47, 0.15).
SIZES = {'rover': (0.43, 0.675), 'cac_bot': (0.26, 0.50)}
MARGIN_STRAIGHT = 0.12
MARGIN_TURN = 0.10
EDGE_MARGIN = 0.15
ARENA = (0.0, 9.0, 0.0, 5.0)

OBSTACLES = [
    ('boulder_1',     2.60, 3.60, 0.18),
    ('boulder_2',     4.10, 3.05, 0.23),
    ('boulder_3',     4.55, 0.85, 0.20),
    ('support_column', 4.50, 2.50, 0.13),
    ('marker_0',      0.05, 1.20, 0.03),
    ('marker_1',      0.05, 3.60, 0.03),
    ('marker_2',      1.10, 0.05, 0.03),
    ('marker_3',      1.10, 4.95, 0.03),
    ('marker_4',      3.70, 2.43, 0.03),
    ('marker_5',      0.88, 0.79, 0.03),
    ('marker_6',      1.37, 4.80, 0.03),
]

# Coverage tour. Every turn point sits in space wide enough for the
# circumscribed radius, and the first leg heads away from boulder_1 so the
# opening turn's drift happens in open ground. See the module docstring.
WAYPOINTS = [
    ('W1  south of start', -2.30, -0.70),
    ('W2  south-west',     -3.10, -1.00),
    ('W3  west',           -3.40, -0.10),
    ('W4  north-west',     -3.20, 1.40),
    ('W5  west of b1',     -2.80, 0.60),
    ('W6  west-centre',    -2.30, -0.20),
    ('W7  south-centre',   -1.70, -1.10),
    ('W8  needle west',    -1.10, -0.90),
    ('W9  needle east',    1.10, -0.79),
    ('W10 south-east',     3.30, -1.20),
    ('W11 east',           3.50, 0.00),
    ('W12 north-east',     3.30, 1.40),
    ('W13 north lane',     1.10, 1.60),
    ('W14 north of b2',    -0.40, 1.64),
    ('W15 north lane',     1.10, 1.60),
    ('W16 needle east',    1.10, -0.79),
    ('W17 needle west',    -1.10, -0.90),
    ('W18 home',           -1.74, 0.00),
]

# ---- control ----------------------------------------------------------------
# Commanded values, not delivered ones. Straight-line drive arrives at ~95% of
# command; turn-in-place at ~32%. The loop closes on ground truth so neither
# figure has to be modelled, but they do set the tolerances: at 0.484 rad/s a
# 0.05 s tick is 0.024 rad, so TURN_TOL below cannot be much tighter.
V_DRIVE = 0.25
W_TURN_MAX = 1.5
W_TURN_MIN = 0.6         # below this the wheels may not break stiction
TURN_GAIN = 3.0
TURN_TOL = 0.06          # rad, finish a turn this close to the bearing
TURN_REENTER = 0.25      # rad, drop back to turning if heading drifts this far
DRIVE_GAIN = 4.0         # was 2.5 with a 0.8 cap, too weak to fix a stale heading
W_MAX_CORRECT = 1.5
ARRIVE_RADIUS = 0.18
WP_TIMEOUT = 75.0
STUCK_WINDOW = 3.0
STUCK_DIST = 0.03
STUCK_YAW = 0.10         # rad; a rover that cannot turn is as stuck as one that cannot drive
RECOVER_ATTEMPTS = 3
HAZARD_RETRIES = 2       # reverse out and re-attempt before giving up on a waypoint
REPEL_RANGE = 1.20       # start steering away from an obstacle at this distance
REPEL_GAIN = 2.2
TICK = 0.05


def point_segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    den = dx * dx + dy * dy
    t = 0.0 if den == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / den))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def check_route(start, waypoints, verbose=True):
    """Straight-line clearance for every leg, turn clearance for every stop."""
    pts = [('start', start[0], start[1])] + list(waypoints)
    violations = []
    if verbose:
        print(f"{'leg':30s} {'len':>5s}  tightest obstacle       {'dist':>5s} {'need':>5s}")
    for i in range(len(pts) - 1):
        (n0, x0, y0), (n1, x1, y1) = pts[i], pts[i + 1]
        worst = None
        for name, ox, oy, r in OBSTACLES:
            d = point_segment_distance(ox, oy, x0, y0, x1, y1)
            need = HALF_WIDTH + r + MARGIN_STRAIGHT
            if worst is None or d - need < worst[1] - worst[2]:
                worst = (name, d, need)
        leg = f"{n0.split()[0]} -> {n1.split()[0]}"
        if worst[1] < worst[2]:
            violations.append((leg, *worst))
        if verbose:
            flag = '' if worst[1] >= worst[2] else '   *** TOO TIGHT'
            print(f"{leg:30s} {math.dist((x0,y0),(x1,y1)):5.2f}  {worst[0]:22s}"
                  f" {worst[1]:5.2f} {worst[2]:5.2f}{flag}")
    for name, x, y in pts:
        for oname, ox, oy, r in OBSTACLES:
            d, need = math.dist((x, y), (ox, oy)), CIRCUMSCRIBED + r + MARGIN_TURN
            if d < need:
                violations.append((f"turn at {name}", oname, d, need))
                if verbose:
                    print(f"turn at {name:22s}       {oname:22s} {d:5.2f} {need:5.2f}"
                          "   *** NO ROOM TO TURN")
        if not (ARENA[0] + HALF_WIDTH + EDGE_MARGIN <= x <= ARENA[1] - HALF_WIDTH - EDGE_MARGIN
                and ARENA[2] + HALF_WIDTH + EDGE_MARGIN <= y <= ARENA[3] - HALF_WIDTH - EDGE_MARGIN):
            violations.append((f"turn at {name}", 'arena edge', 0.0, 0.0))
            if verbose:
                print(f"turn at {name:22s}       arena edge             *** OUTSIDE")
    return violations


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class MappingTour(Node):
    def __init__(self, track_path):
        super().__init__('mapping_tour')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.pose = None
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(TFMessage, '/ground_truth/pose', self.on_gt, 10)
        self.track = open(track_path, 'w', newline='')
        self.writer = csv.writer(self.track)
        self.writer.writerow(['t', 'x', 'y', 'yaw', 'waypoint', 'state'])
        self.state = 'init'
        self.target = ''

    def on_gt(self, msg):
        for tr in msg.transforms:
            if tr.child_frame_id == 'cac_rover':
                t = tr.transform.translation
                self.pose = (t.x, t.y, yaw_of(tr.transform.rotation))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = v, w
        self.cmd.publish(m)

    def spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def stop(self):
        for _ in range(5):
            self.publish(0.0, 0.0)
            self.spin(0.02)

    def log_pose(self):
        if self.pose:
            self.writer.writerow([f'{self.now():.3f}', f'{self.pose[0]:.4f}',
                                  f'{self.pose[1]:.4f}', f'{self.pose[2]:.4f}',
                                  self.target, self.state])

    def wait_for_pose(self, timeout=15.0):
        end = time.time() + timeout
        while self.pose is None and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.pose is not None

    # -- safety ---------------------------------------------------------------
    def nearest(self):
        x, y, _ = self.pose
        return min(((math.dist((x, y), (ox, oy)) - r, n, ox, oy, r)
                    for n, ox, oy, r in OBSTACLES), key=lambda t: t[0])

    def hazard(self):
        x, y, _ = self.pose
        if not (ARENA[0] + HALF_WIDTH <= x <= ARENA[1] - HALF_WIDTH
                and ARENA[2] + HALF_WIDTH <= y <= ARENA[3] - HALF_WIDTH):
            return f'geofence at ({x:.2f}, {y:.2f})'
        gap, name, _, _, _ = self.nearest()
        if gap < HALF_WIDTH + 0.02:
            return f'contact range of {name} (gap {gap:.2f} m)'
        return None

    def repulsion(self, yaw):
        """Yaw bias that steers away from the nearest obstacle inside REPEL_RANGE."""
        gap, name, ox, oy, _ = self.nearest()
        if gap > REPEL_RANGE:
            return 0.0, None
        x, y, _ = self.pose
        # Positive bias turns left; push away from whichever side the obstacle is on.
        side = wrap(math.atan2(oy - y, ox - x) - yaw)
        strength = REPEL_GAIN * (REPEL_RANGE - gap) / REPEL_RANGE
        if abs(side) > math.pi / 2:
            return 0.0, None          # obstacle is behind us, driving away already
        return -math.copysign(strength, side), name

    def back_off(self, seconds=2.5, turn=0.0):
        self.state = 'backoff'
        end = time.time() + seconds
        while time.time() < end:
            self.publish(-0.22, turn)
            self.spin(TICK)
            self.log_pose()
        self.stop()

    # -- waypoint follower ----------------------------------------------------
    def goto(self, name, tx, ty):
        self.target = name
        t_start = self.now()
        stuck_attempts = 0
        hazards = 0
        last_pos, last_yaw, last_t = self.pose[:2], self.pose[2], self.now()
        while True:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.pose is None:
                continue
            x, y, yaw = self.pose
            self.log_pose()

            haz = self.hazard()
            if haz:
                hazards += 1
                if hazards > HAZARD_RETRIES or haz.startswith('geofence'):
                    self.stop()
                    return 'hazard', haz, math.dist((x, y), (tx, ty))
                # Reverse out while turning away from the obstacle, then retry.
                _, _, ox, oy, _ = self.nearest()
                side = wrap(math.atan2(oy - y, ox - x) - yaw)
                self.back_off(2.5, turn=math.copysign(0.8, side))
                last_pos, last_yaw, last_t = self.pose[:2], self.pose[2], self.now()
                continue

            d = math.dist((x, y), (tx, ty))
            if d <= ARRIVE_RADIUS:
                self.stop()
                return 'reached', f'{self.now() - t_start:.1f}s', d
            if self.now() - t_start > WP_TIMEOUT:
                self.stop()
                return 'timeout', f'{d:.2f} m short', d

            err = wrap(math.atan2(ty - y, tx - x) - yaw)
            turning = self.state == 'turn'
            if abs(err) > (TURN_TOL if turning else TURN_REENTER):
                self.state = 'turn'
                self.publish(0.0, math.copysign(
                    clamp(TURN_GAIN * abs(err), W_TURN_MIN, W_TURN_MAX), err))
            else:
                self.state = 'drive'
                bias, _ = self.repulsion(yaw)
                self.publish(V_DRIVE, clamp(DRIVE_GAIN * err + bias,
                                            -W_MAX_CORRECT, W_MAX_CORRECT))

            if self.now() - last_t >= STUCK_WINDOW:
                moved = math.dist((x, y), last_pos)
                turned = abs(wrap(yaw - last_yaw))
                frozen = ((self.state == 'drive' and moved < STUCK_DIST)
                          or (self.state == 'turn' and turned < STUCK_YAW
                              and moved < STUCK_DIST))
                if frozen:
                    stuck_attempts += 1
                    if stuck_attempts > RECOVER_ATTEMPTS:
                        self.stop()
                        return 'stuck', f'{moved:.3f} m / {math.degrees(turned):.1f} deg in {STUCK_WINDOW:.0f}s', d
                    self.get_logger().warn(
                        f'stuck in {self.state}: {moved:.3f} m, '
                        f'{math.degrees(turned):.1f} deg in {STUCK_WINDOW:.0f}s; reversing')
                    self.back_off(2.5, turn=0.8)
                last_pos, last_yaw, last_t = self.pose[:2], self.pose[2], self.now()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='rover', choices=sorted(SIZES),
                    help='which urdf/<model>.urdf.xacro: sets the clearances')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--unstick', action='store_true',
                    help='reverse away from the nearest obstacle and exit')
    ap.add_argument('--track', default='/tmp/mapping_tour_track.csv')
    args = ap.parse_args()
    global HALF_WIDTH, CIRCUMSCRIBED
    HALF_WIDTH, CIRCUMSCRIBED = SIZES[args.model]

    if args.dry_run:
        v = check_route((-3.5, 0.0), WAYPOINTS)
        print(f"\n{len(v)} violation(s)")
        return

    rclpy.init()
    node = MappingTour(args.track)
    if not node.wait_for_pose():
        node.get_logger().error('no /ground_truth/pose; is sim.launch.py up?')
        rclpy.shutdown()
        return

    x, y, yaw = node.pose
    gap, oname, _, _, _ = node.nearest()
    print(f'start ground truth ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg; '
          f'nearest {oname} gap {gap:.2f} m')

    if args.unstick:
        node.back_off(3.0)
        gap, oname, _, _, _ = node.nearest()
        print(f'after backing off: ({node.pose[0]:.3f}, {node.pose[1]:.3f}), '
              f'nearest {oname} gap {gap:.2f} m')
        rclpy.shutdown()
        return

    violations = check_route((x, y), WAYPOINTS)
    if violations:
        print(f'\nREFUSING TO DRIVE: {len(violations)} clearance violation(s)')
        rclpy.shutdown()
        return
    print('\nall legs clear; driving\n')

    results = []
    t0 = node.now()
    for name, tx, ty in WAYPOINTS:
        outcome, detail, dist = node.goto(name, tx, ty)
        px, py, _ = node.pose
        print(f'{name:20s} {outcome:8s} {detail:34s} at ({px:.2f}, {py:.2f})', flush=True)
        results.append((name, outcome, detail, px, py))
        if outcome == 'hazard':
            print('  hazard stops the tour')
            break
    node.stop()

    print(f'\n{"-"*72}\ntour finished in {node.now() - t0:.0f}s sim time')
    reached = sum(1 for r in results if r[1] == 'reached')
    print(f'waypoints reached: {reached}/{len(WAYPOINTS)}')
    for name, outcome, detail, px, py in results:
        if outcome != 'reached':
            print(f'  {outcome}: {name} ({detail}) at ({px:.2f}, {py:.2f})')
    node.track.close()
    print(f'ground truth track: {args.track}')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
