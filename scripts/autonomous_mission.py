#!/usr/bin/env python3
"""
FULL AUTONOMY mission for cac_bot, 2027 rulebook: sensors only.

    ros2 launch cac_sim autonomy.launch.py variant:=random seed:=3     # brings this up last

What the rover knows before it starts (all of it public, fixed by the rulebook
or measured at setup): the arena's size and zone lines (arena_layout.py), the
berm target, and where its own start-zone markers stand (gen_competition.MARKERS).
What it does NOT get: obstacle positions, the dig pile's position, its start
pose, ground truth. Everything else comes from:

    pose      TF arena -> base_footprint
              = marker anchor (marker_localizer.py) o RTAB-Map o EKF (wheels + gyro)
    travel    Nav2 NavigateToPose (Smac + RPP on RTAB-Map's grid, the depth
              obstacles, crater_detector.py, arena_keepout.py)
    the pile  depth camera: sand-coloured points above the ground plane in the
              excavation zone (PileFinder below)
    digging   Loader's straight-line moves on the TF pose (loader_mission.py)

THE CYCLE (arena frame, x east, (0, 0) the SW corner)

  0 anchor    wait for the marker anchor; if the start heading shows no marker,
              turn in place in 30 deg steps, stopping to look (marker frames are
              ignored while turning) until it fixes
  1 out       Nav2 to a look-out pose 0.6 m west of the excavation zone (x 6.9),
              trying y 2.5, 3.6, 1.4 in turn
  2 find      look east (and +-35 deg) for the pile; its west face and its
              centre y become the dig lane
  3 dig       Nav2 to 1.15 m short of the face on the lane, re-measure the face,
              then per scoop: run in with the bucket down until the back wall is
              past the face or the push stalls, lift, back off, dump into the hopper
  4 carry     Nav2 to the berm approach (0.7 m east of the drop point, facing
              west), align, straight in until the gate's drop line is on the berm
  5 unload    gate open, agitate, creep back east, gate shut
  6 repeat    for --cycles while the clock allows another; the second cycle
              unloads on its own strip (--unload-strips) so it never drives
              into the first load

    /mission/status   std_msgs/String JSON (state, cycle, t, events), for the evaluator

ON THE REAL ROVER (launch/rover_autonomy.launch.py, Jetson)

    --real         wall clock instead of /clock
    --drive-only   no arm or gate: the team ESP32 link (rover_bridge.py
                   mcu_protocol:=drive) carries the wheels only. Every phase runs
                   as above, but arm moves return at once, a "scoop" stops at the
                   approach point (it never pushes the bucket into the pile), and
                   the unload is a pause at the drop line. It tests what the
                   Jetson has to get right first: the anchor, the Nav2 legs, the
                   pile finder and the straight lane moves.
                   No arm or gate geometry is used either (the real arm is being
                   rebuilt, 2026-12-19): every stop is placed by the CHASSIS,
                   --nose m from base_footprint to its front-most point.
                   The dig stop leaves --face-gap between nose and pile face;
                   the unload stop leaves --berm-gap between nose and the berm
                   target's near (east) edge, so it never drives onto the berm.
                   No arm or gate topics are published.
    --pile X,Y     skip the pile search: the west face at arena x X, lane y Y
                   (when no pile is built yet, or to test the legs alone)
"""

import argparse
import json
import math
import os
import struct
import sys
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import GetCostmap
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A                # noqa: E402
import competition_mission as CM        # noqa: E402  (unload constants, gate_reach)
import loader_mission as L              # noqa: E402
import crater_detector as CD     # noqa: E402  (cloud_frame)
from loader_mission import clamp, wrap  # noqa: E402

# the colour cloud nav.launch.py makes for the pile finder (decimation 2)
CLOUD_TOPIC = '/nav/rgb_cloud_fine'

# Nav2 error codes worth naming in the log
NAV_ERRORS = {104: 'PATIENCE_EXCEEDED', 105: 'FAILED_TO_MAKE_PROGRESS', 106: 'NO_VALID_CONTROL',
              205: 'START_OCCUPIED', 206: 'GOAL_OCCUPIED', 208: 'NO_VALID_PATH'}


def tf_matrix(t):
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


def cloud_xyzrgb(msg, step):
    """(N x 3 xyz, N x 3 rgb in 0..1 or None) from a PointCloud2, every step-th point."""
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)[::step]
    xyz = np.empty((raw.shape[0], 3), dtype=np.float32)
    for k, name in enumerate('xyz'):
        xyz[:, k] = raw[:, off[name]:off[name] + 4].copy().view(np.float32).ravel()
    rgb = None
    key = 'rgb' if 'rgb' in off else ('rgba' if 'rgba' in off else None)
    if key:
        b = raw[:, off[key]:off[key] + 4].astype(np.float32) / 255.0   # little-endian B G R A
        rgb = b[:, [2, 1, 0]]
    ok = np.isfinite(xyz).all(axis=1)
    return xyz[ok], (rgb[ok] if rgb is not None else None)


class PileFinder:
    """The dig pile from the depth camera, in the arena frame.

    Ground plane fitted per frame (base frame, 0.6-2.6 m ahead, near z 0); the
    pile is the points 0.04-0.35 m above it, inside the excavation zone, that
    are SAND-COLOURED (red well above blue: the cubes are (0.80, 0.68, 0.45),
    the boulders grey). Cells of 5 cm; the largest connected blob wins. Returns
    its west face x (the 10th percentile of its x) and centre y."""

    def __init__(self, node):
        self.node = node
        self.cells = {}        # (i, j) arena -> hits
        self.height = {}       # (i, j) -> tallest point above the ground plane seen
        self.low = {}          # (i, j) -> lowest point seen (any colour), clipped at 0
        self.frames = 0

    def reset(self):
        self.cells, self.height, self.low, self.frames = {}, {}, {}, 0

    def add(self, msg, T_ac):
        """msg: the camera cloud; T_ac: arena <- camera, 4x4."""
        xyz, rgb = cloud_xyzrgb(msg, 1)     # /nav/rgb_cloud_fine is already decimated (~100k)
        if len(xyz) < 100:
            return
        pa = (T_ac[:3, :3] @ xyz.T).T + T_ac[:3, 3]
        rng = np.linalg.norm(xyz, axis=1)
        keep = (rng > 0.6) & (rng < 3.2)
        pa = pa[keep]
        rgb = rgb[keep] if rgb is not None else None
        # the arena's z is the marker anchor's guess; fit the ground locally instead
        g = pa[np.abs(pa[:, 2] - np.median(pa[:, 2])) < 0.15]
        if len(g) < 100:
            return
        A_ = np.c_[g[:, 0], g[:, 1], np.ones(len(g))]
        sol, *_ = np.linalg.lstsq(A_, g[:, 2], rcond=None)
        for _ in range(2):
            res = g[:, 2] - A_ @ sol
            inl = np.abs(res) < 0.03
            if inl.sum() < 80:
                break
            sol, *_ = np.linalg.lstsq(A_[inl], g[inl, 2], rcond=None)
        h = pa[:, 2] - (sol[0] * pa[:, 0] + sol[1] * pa[:, 1] + sol[2])
        m = self.EDGE
        area = (pa[:, 0] > A.EXCAVATION_X0 - 0.2) & (pa[:, 0] < A.ARENA_X - m) \
            & (pa[:, 1] > m) & (pa[:, 1] < A.ARENA_Y - m)
        # the ground around every cell, whatever its colour (crater floors clipped to 0)
        lo = {}
        for c, hh in zip(map(tuple, np.floor(pa[area, :2] / 0.05).astype(int)), h[area]):
            lo[c] = min(lo.get(c, 1.0), max(0.0, float(hh)))
        for c, hh in lo.items():
            self.low[c] = min(self.low.get(c, 1.0), hh)
        sel = area & (h > 0.04) & (h < 0.35)
        if rgb is not None:
            sel &= (rgb[:, 0] - rgb[:, 2] > 0.18) & (rgb[:, 0] > 0.45)
        pts, hs = pa[sel], h[sel]
        frame = {}
        for (i, j), hh in zip(map(tuple, np.floor(pts[:, :2] / 0.05).astype(int)), hs):
            frame[(i, j)] = max(frame.get((i, j), 0.0), float(hh))
        for c, hh in frame.items():
            self.cells[c] = self.cells.get(c, 0) + 1
            self.height[c] = max(self.height.get(c, 0.0), hh)
        self.frames += 1

    EDGE = 0.15     # ignore the outer band of the arena (heightmap rim, wall feet)
    STEP = 0.12

    def step(self, c):
        i, j = c
        lows = [self.low[n] for n in ((i + a, j + b) for a in range(-3, 4) for b in range(-3, 4))
                if n in self.low and n not in self.cells]
        return self.height.get(c, 0.0) - min(lows) if lows else 0.0

    def result(self, min_hits=2):
        good = {c for c, n in self.cells.items() if n >= min_hits}
        best = []
        seen = set()
        for c in good:
            if c in seen:
                continue
            comp, stack = [], [c]
            seen.add(c)
            while stack:
                i, j = stack.pop()
                comp.append((i, j))
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        n = (i + di, j + dj)
                        if n in good and n not in seen:
                            seen.add(n)
                            stack.append(n)
            # the pile is a 0.2 m block with a vertical face: a cell 0.12 m above
            # ground seen within 0.15 m of it. Smooth swells and the pad edge are
            # sand-coloured too but never that steep; a fitted plane tilted by a
            # swell lifts whole areas, not a step (2026-12-10: a blob at the
            # arena's south edge won over the real pile on height alone)
            tall = sum(1 for c in comp if self.step(c) > self.STEP)
            if tall >= 4 and len(comp) > len(best):
                best = comp
        if len(best) < 6:
            return None
        xs = np.array([(i + 0.5) * 0.05 for i, _ in best])
        ys = np.array([(j + 0.5) * 0.05 for _, j in best])
        return {'face_x': float(np.percentile(xs, 10)), 'y': float(np.median(ys)),
                'y_span': [float(ys.min()), float(ys.max())], 'cells': len(best), 'comp': best}


class AutoLoader(L.Loader):
    """The Loader, seeing itself through TF (arena frame) and travelling with Nav2."""

    def __init__(self, sim_time=True, drive_only=False):
        super().__init__(sim_time)
        self.drive_only = drive_only
        if drive_only:
            # nothing on the link takes arm or gate setpoints: drop Loader's 20 Hz re-send
            for t in list(self.timers):
                if abs(t.timer_period_ns - 50_000_000) < 1000:
                    self.destroy_timer(t)
            # and no /arm/lift_cmd or /hopper/gate_cmd at all: the rebuilt arm's
            # controller must never see the CAD arm's setpoints
            self.destroy_publisher(self.lift_pub)
            self.destroy_publisher(self.gate_pub)
        # drive-only stops, chassis geometry (main() sets them from --nose etc.)
        self.nose, self.face_gap, self.berm_gap = 0.24, 0.30, 0.10
        # Loader subscribes to ground truth for the bench harness; autonomy must not.
        for s in list(self.subscriptions):
            if s.topic_name == '/ground_truth/pose':
                self.destroy_subscription(s)
        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.tfl = TransformListener(self.tf, self, spin_thread=False)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.costmap_cli = self.create_client(GetCostmap, '/global_costmap/get_costmap')
        self.status_pub = self.create_publisher(String, '/mission/status', 10)
        self.loc_status = {}
        self.create_subscription(String, '/localization/status', self.on_loc, 10)
        # safety_monitor.py: stuck (wheels spinning / stalled), tilt, localisation jumps
        self.safety, self.safety_t = {}, -1e9
        self.stuck_since = self.tilt_since = -1e9
        self.create_subscription(String, '/safety/status', self.on_safety, 10)
        # The camera cloud is subscribed only while looking (look_for_pile): the rest
        # of the time nothing reads it, and taking it costs a deserialization per frame.
        self.cloud = None
        self.cloud_sub = None
        self.state, self.cycle, self.events = 'INIT', 0, []
        self.cycles_done = 0
        self.t0 = None
        self.create_timer(0.02, self.update_pose)
        self.create_timer(1.0, self.publish_status)

    def on_gt(self, msg):           # never: see __init__
        pass

    # rear corners of the body from base_footprint (evaluate_run.BODY), and how far
    # inside the arena edge they must stay when reversing (the real arena has walls)
    REAR, HALF_W, EDGE_MARGIN = -0.25, 0.27, 0.35

    def rear_clear(self, p):
        """Are both rear corners at least EDGE_MARGIN inside the arena at pose p?"""
        x, y, th = p
        c, s = math.cos(th), math.sin(th)
        m = self.EDGE_MARGIN
        for fy in (-self.HALF_W, self.HALF_W):
            cx, cy = x + c * self.REAR - s * fy, y + s * self.REAR + c * fy
            if not (m <= cx <= A.ARENA_X - m and m <= cy <= A.ARENA_Y - m):
                return False
        return True

    def lethal_probe(self):
        """A function (arena x, y) -> True on a LETHAL cell of Nav2's global costmap (what has
        been mapped: boulders, craters, the keep-out band), or None if the costmap or TF is
        not available."""
        if not self.costmap_cli.service_is_ready():
            return None
        fut = self.costmap_cli.call_async(GetCostmap.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 1.5:
            time.sleep(0.02)
        if not fut.done() or fut.result() is None:
            return None
        m = fut.result().map
        md = m.metadata
        try:
            T = tf_matrix(self.tf.lookup_transform(m.header.frame_id or 'map', 'arena', Time()).transform)
        except TransformException:
            return None
        grid = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(md.size_y, md.size_x)

        def lethal(ax, ay):
            q = T @ np.array([ax, ay, 0.0, 1.0])
            i = int((q[0] - md.origin.position.x) / md.resolution)
            j = int((q[1] - md.origin.position.y) / md.resolution)
            return 0 <= i < md.size_x and 0 <= j < md.size_y and grid[j, i] == 254
        return lethal

    def free_behind(self, max_d=2.0):
        """Metres the rover can reverse before its rear comes within 0.1 m of a lethal cell
        (lethal_probe), or max_d. None if the costmap or TF is not available."""
        lethal = self.lethal_probe()
        if lethal is None:
            return None
        x, y, th = self.pose
        c, s_ = math.cos(th), math.sin(th)
        for d in np.arange(0.0, max_d + 1e-6, 0.05):
            bx = self.REAR - 0.05 - d               # body x of the probe line, behind the rear
            for fy in np.linspace(-self.HALF_W, self.HALF_W, 7):
                if lethal(x + c * bx - s_ * fy, y + s_ * bx + c * fy):
                    return max(0.0, d - 0.10)
        return max_d

    # the referee's body box (evaluate_run.BODY: front, rear, half-width), + a margin
    BODY_F, BODY_R, BODY_HW, SWEEP_MARGIN = 0.50, -0.25, 0.27, 0.08

    def turn_clear(self, yaw):
        """True if turning in place from the current heading to `yaw` keeps the body box
        (+ SWEEP_MARGIN) off every lethal cell, checked every 0.05 rad of the sweep. True
        too when the costmap is unavailable (nothing known against it). 2026-12-14,
        crowded seed 1: the pile look-around at (6.9, 1.4) turned the corners into two
        boulders 0.55-0.6 m away, three contacts, in two runs in a row."""
        lethal = self.lethal_probe()
        if lethal is None:
            return True
        x, y, th0 = self.pose
        m = self.SWEEP_MARGIN
        d = math.atan2(math.sin(yaw - th0), math.cos(yaw - th0))
        pts = [(bx, by) for bx in np.linspace(self.BODY_R - m, self.BODY_F + m, 9)
               for by in np.linspace(-self.BODY_HW - m, self.BODY_HW + m, 6)]
        for k in range(int(abs(d) / 0.05) + 2):
            th = th0 + d * min(1.0, k * 0.05 / max(abs(d), 1e-6))
            c, s_ = math.cos(th), math.sin(th)
            if any(lethal(x + c * bx - s_ * by, y + s_ * bx + c * by) for bx, by in pts):
                return False
        return True

    GOAL_MARGIN = 0.12      # m kept between the body box and a lethal cell at a goal

    def spot_clear(self, x, y, yaw, lethal, margin=None):
        """True if the body box at arena pose (x, y, yaw), grown by `margin`, covers no
        lethal cell. The inflated band (cost 253) is NOT enough: it marks only where the
        steering point must not go, while the box reaches past it."""
        m = self.GOAL_MARGIN if margin is None else margin
        c, s_ = math.cos(yaw), math.sin(yaw)
        for bx in np.arange(self.BODY_R - m, self.BODY_F + m + 1e-6, 0.05):
            for by in np.arange(-self.BODY_HW - m, self.BODY_HW + m + 1e-6, 0.05):
                if lethal(x + c * bx - s_ * by, y + s_ * bx + c * by):
                    return False
        return True

    def clear_goal(self, x, y, yaw, lethal=None, reach=0.8):
        """(x, y), or the nearest pose within `reach` m (same heading, inside the arena)
        whose body box is clear (spot_clear). None if no such pose. The costmap not
        being available leaves the goal as it is. 2026-12-19, random 42: the first pile
        look-out (6.90, 2.50) put the rover's side 0.0 m from boulder 5 (6.98, 2.29), and
        Nav2 rubbed past it chasing a goal the body could not reach."""
        lethal = lethal or self.lethal_probe()
        if lethal is None or self.spot_clear(x, y, yaw, lethal):
            return x, y
        cands = sorted(((dx, dy) for dx in np.arange(-reach, reach + 1e-6, 0.1)
                        for dy in np.arange(-reach, reach + 1e-6, 0.1)
                        if 0 < math.hypot(dx, dy) <= reach + 1e-6),
                       key=lambda d: math.hypot(*d))
        for dx, dy in cands:
            gx, gy = x + dx, y + dy
            if not (0.5 <= gx <= A.ARENA_X - 0.5 and 0.5 <= gy <= A.ARENA_Y - 0.5):
                continue
            if self.spot_clear(gx, gy, yaw, lethal):
                return float(gx), float(gy)
        return None

    def straight(self, v, lane_y, until, timeout=30, stall=None, heading=0.0):
        """Loader.straight, but a REVERSE move also ends when the rear would come within
        EDGE_MARGIN of the arena edge, or within 0.1 m of a mapped obstacle behind it
        (free_behind; 2026-12-13, slalom seed 1: the back-out after unloading touched
        two boulders of the column behind the berm strip). Reversing is blind (the camera faces forward):
        2026-12-13, slalom seed 1, the retry back-off after failed Nav2 goals reversed
        the rover over the west edge, where it stuck with its wheels spinning and the
        wheel odometry walked the pose estimate 6 m away."""
        if v < 0:
            if not self.rear_clear(self.pose):
                self.event('safety', f'no reverse at ({self.pose[0]:.2f}, {self.pose[1]:.2f}): '
                                     f'rear within {self.EDGE_MARGIN} m of the arena edge')
                return 'edge'
            free = self.free_behind()
            if free is not None and free < 0.03:
                self.event('safety', f'no reverse at ({self.pose[0]:.2f}, {self.pose[1]:.2f}): '
                                     f'obstacle right behind')
                return 'obstacle'
            x0, y0 = self.pose[0], self.pose[1]
            done = until
            until = lambda p: (done(p) or not self.rear_clear(p)    # noqa: E731
                               or (free is not None and math.hypot(p[0] - x0, p[1] - y0) >= free))
            return super().straight(v, lane_y, until, timeout=timeout, stall=stall, heading=heading)
        # Forward: stop on a safety trip. Pushing into the pile (stall given), spinning
        # wheels are the pile holding: a stall. The stall test in Loader.straight reads
        # the TF pose, which is built from the wheels and keeps moving while they spin.
        t_start, why = self.now(), {}
        done = until

        def until(p):
            if done(p):
                return True
            if stall is not None and self.safety.get('stuck') == 'slip' and self.stuck_since >= t_start:
                why['r'] = 'stalled'
                return True
            trip = self.safety_trip(t_start, pushing=stall is not None)
            if trip:
                why['r'] = 'safety'
                self.event('safety', f'straight move stopped: {trip}')
                return True
            return False
        r = super().straight(v, lane_y, until, timeout=timeout, stall=stall, heading=heading)
        return why.get('r', r)

    def arm_to(self, q, secs):
        if self.drive_only:         # no arm on the link: nothing to wait for
            self.q = q
            return
        super().arm_to(q, secs)

    def dump(self):
        if self.drive_only:
            self.event('dig', 'drive-only: no dump')
            return
        super().dump()

    def on_loc(self, m):
        self.loc_status = json.loads(m.data)

    def on_safety(self, m):
        s, now = json.loads(m.data), self.now()
        old = self.safety
        if s.get('stuck') and not old.get('stuck'):
            self.stuck_since = now
            self.event('safety', f'stuck ({s["stuck"]}): wheels {s.get("wheel_m")} m, lidar {s.get("scan_m")} m')
        if s.get('tilt') != old.get('tilt', 'ok') and s.get('tilt') != 'ok':
            if s.get('tilt') == 'stop':
                self.tilt_since = now
            self.event('safety', f'tilt {s["tilt"]}: {s.get("tilt_deg")} deg')
        for k in ('map_jumps', 'anchor_jumps'):
            if old and s.get(k, 0) > old.get(k, 0):
                self.event('safety', f'{k[:-1]}: {s.get("last_jump")}')
        self.safety, self.safety_t = s, now

    def safety_trip(self, since, pushing=False):
        """Why a forward move started at `since` must stop, or None. pushing: the
        bucket is being driven into the pile on purpose, where spinning wheels mean
        the pile is holding (straight() reports that as a stall, not a trip)."""
        s = self.safety
        if not s or self.now() - self.safety_t > 2.0:
            return None                      # no monitor (or it died): no trips, the old behaviour
        if s.get('tilt') == 'stop' and self.tilt_since >= since:
            return f'tilt {s.get("tilt_deg")} deg'
        if s.get('stuck') and self.stuck_since >= since and not pushing:
            return f'stuck ({s["stuck"]}: wheels {s.get("wheel_m")} m, lidar {s.get("scan_m")} m)'
        return None

    def on_cloud(self, m):
        self.cloud = m

    def update_pose(self):
        try:
            t = self.tf.lookup_transform('arena', 'base_footprint', Time()).transform
        except TransformException:
            return
        self.pose = (t.translation.x, t.translation.y, L.yaw_of(t.rotation))

    def event(self, kind, text):
        t = round(self.now() - self.t0, 1) if self.t0 else 0.0
        self.events.append([kind, t, text])
        self.get_logger().info(f'[{kind}] {text}')

    def set_state(self, s):
        self.state = s
        self.event('state', s)

    def publish_status(self):
        self.status_pub.publish(String(data=json.dumps({
            'state': self.state, 'cycle': self.cycle, 'cycles_done': self.cycles_done,
            't': round(self.now() - self.t0, 1) if self.t0 else 0.0,
            'pose': [round(v, 3) for v in self.pose] if self.pose else None,
            'events': self.events[-40:]})))

    # ------------------------------------------------------------------ nav
    def nav_to(self, x, y, yaw, timeout=150.0, tries=3, adjust=False):
        """Nav2 to the base_footprint pose (x, y, yaw) in the arena. The goal is
        sent in map (Nav2's global frame) as the pivot_link pose, which is what
        Nav2 steers. Returns True on success.

        adjust=True, for goals that only need to be NEAR a spot (the pile look-outs):
        a goal whose body box would touch a mapped obstacle moves to the nearest clear
        pose (clear_goal), before sending and again whenever the map changes under it
        on the way (obstacles near the goal are often only mapped on the approach)."""
        if not self.nav.wait_for_server(timeout_sec=30.0):
            self.event('error', 'navigate_to_pose server not up')
            return False
        k, resends, moves = 0, 0, 0
        x0, y0 = x, y
        while k < tries:
            if adjust:
                g2 = self.clear_goal(x0, y0, yaw)
                if g2 is None:
                    self.event('nav', f'goal ({x0:.2f}, {y0:.2f}) blocked by mapped obstacles, '
                                      f'no clear pose within 0.8 m')
                    return False
                if math.hypot(g2[0] - x, g2[1] - y) > 1e-3:
                    self.event('nav', f'goal ({x0:.2f}, {y0:.2f}) too close to a mapped obstacle: '
                                      f'moved to ({g2[0]:.2f}, {g2[1]:.2f})')
                x, y = g2
            try:
                M = tf_matrix(self.tf.lookup_transform('map', 'arena', Time()).transform)
            except TransformException as e:
                self.event('error', f'no arena -> map: {e}')
                return False
            px, py = x + L.PIVOT_X * math.cos(yaw), y + L.PIVOT_X * math.sin(yaw)
            q = M @ np.array([px, py, 0.0, 1.0])
            myaw = yaw + math.atan2(M[1, 0], M[0, 0])
            g = NavigateToPose.Goal()
            g.pose = PoseStamped()
            g.pose.header.frame_id = 'map'
            g.pose.header.stamp = self.get_clock().now().to_msg()
            g.pose.pose.position.x, g.pose.pose.position.y = float(q[0]), float(q[1])
            g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
            fut = self.nav.send_goal_async(g)
            while not fut.done():
                time.sleep(0.05)
            gh = fut.result()
            if not gh.accepted:
                self.event('nav', f'goal ({x:.2f}, {y:.2f}) rejected')
                k += 1
                continue
            rf = gh.get_result_async()
            t0 = self.now()
            t_near = None
            arrived = False
            tripped = None
            jumps0 = self.safety.get('anchor_jumps', 0)
            t_check = self.now()
            while not rf.done():
                if adjust and moves < 4 and self.now() - t_check > 2.0:
                    t_check = self.now()
                    lethal = self.lethal_probe()
                    if lethal is not None and not self.spot_clear(x, y, yaw, lethal):
                        gh.cancel_goal_async()
                        tripped = 'retarget'
                        break
                trip = self.safety_trip(t0)
                if trip:
                    gh.cancel_goal_async()
                    tripped = trip
                    break
                if self.safety.get('anchor_jumps', 0) > jumps0 and resends < 3:
                    # the tag anchor moved: the goal was sent in map with the old arena -> map
                    gh.cancel_goal_async()
                    tripped = 'resend'
                    break
                if self.now() - t0 > timeout:
                    gh.cancel_goal_async()
                    self.event('nav', f'goal ({x:.2f}, {y:.2f}) timed out')
                    break
                # Close enough: on the spot but not at the heading, which this
                # controller (no turning in place) can take minutes to settle;
                # every caller aligns the heading itself next. 2026-12-13,
                # schematic seed 1: 175 s dithering 0.2 m from the berm approach.
                if math.hypot(self.pose[0] - x, self.pose[1] - y) < 0.25:
                    t_near = t_near or self.now()
                    if self.now() - t_near > 3.0:
                        gh.cancel_goal_async()
                        arrived = True
                        break
                else:
                    t_near = None
                time.sleep(0.1)
            if tripped == 'retarget':
                moves += 1
                continue            # the top of the loop finds the new clear pose
            if tripped == 'resend':
                resends += 1
                self.stop(0.3)
                self.event('nav', f'tag anchor moved: goal ({x:.2f}, {y:.2f}) sent again')
                continue
            if tripped:
                self.stop(0.3)
                self.event('nav', f'attempt {k + 1} to ({x:.2f}, {y:.2f}) stopped by safety: {tripped}')
                k += 1
                # back out the way it came (reverse is guarded: never over an edge or into
                # a mapped obstacle), then let Nav2 plan again from where it really is
                self.straight(-0.12, self.pose[1],
                              lambda p, s=self.pose: math.hypot(p[0] - s[0], p[1] - s[1]) > 0.3,
                              timeout=6, heading=self.pose[2])
                continue
            if arrived:
                self.stop(0.3)
                ex, ey, eth = self.pose
                self.event('nav', f'at ({x:.2f}, {y:.2f}) in {self.now() - t0:.0f} s, off by '
                                  f'{math.hypot(ex - x, ey - y):.2f} m / {math.degrees(wrap(eth - yaw)):+.0f} deg '
                                  f'(heading left to align)')
                return True
            res = rf.result() if rf.done() else None
            if res is not None and res.status == 4:     # SUCCEEDED
                ex, ey, eth = self.pose
                self.event('nav', f'reached ({x:.2f}, {y:.2f}) in {self.now() - t0:.0f} s, '
                                  f'off by {math.hypot(ex - x, ey - y):.2f} m / '
                                  f'{math.degrees(wrap(eth - yaw)):+.0f} deg')
                return True
            code = getattr(res.result, 'error_code', 0) if res is not None else -1
            self.event('nav', f'attempt {k + 1} to ({x:.2f}, {y:.2f}) failed: '
                              f'{NAV_ERRORS.get(code, code)}')
            k += 1
            if k == 1:
                # Face the goal first: Smac (Reeds-Shepp, r 0.6 m) cannot turn the rover
                # round in a pocket, and the rover can, in place. 2026-12-13, slalom seed 1:
                # the anchor search had left it facing the west edge between the start
                # markers and the north band, and every goal came back NO_VALID_PATH.
                self.face(x, y)
                continue
            # back off whatever it is pressed against (never over an edge), then retry
            self.straight(-0.12, self.pose[1], lambda p, s=self.pose: math.hypot(p[0] - s[0], p[1] - s[1]) > 0.25,
                          timeout=6, heading=self.pose[2])
        return False

    def face(self, x, y):
        """Turn in place towards arena point (x, y), if more than 30 deg off and the point
        is more than 1.5 m away (close by, Nav2's own arcs do better than a pivot)."""
        bearing = math.atan2(y - self.pose[1], x - self.pose[0])
        far = math.hypot(x - self.pose[0], y - self.pose[1]) > 1.5
        if far and abs(wrap(bearing - self.pose[2])) > math.radians(30):
            self.event('nav', f'turning in place to face ({x:.2f}, {y:.2f})')
            self.align(bearing, tol=0.15, timeout=25)

    # ------------------------------------------------------------------ sensing
    def T_arena(self, frame, stamp=None):
        st = Time() if stamp is None else Time.from_msg(stamp)
        return tf_matrix(self.tf.lookup_transform('arena', frame, st, timeout=Duration(seconds=0.2)).transform)

    def look_for_pile(self, finder, secs=2.0):
        """Feed the finder camera frames for secs while standing still."""
        self.cloud = None
        self.cloud_sub = self.create_subscription(PointCloud2, CLOUD_TOPIC, self.on_cloud,
                                                  qos_profile_sensor_data)
        try:
            self._look(finder, secs)
        finally:
            self.destroy_subscription(self.cloud_sub)
            self.cloud_sub, self.cloud = None, None

    def _look(self, finder, secs):
        # the first frame can take a moment once subscribed: count the time from it
        t_wait = self.now()
        while self.cloud is None and self.now() - t_wait < 2.0:
            time.sleep(0.02)
        if self.cloud is None:
            self.get_logger().warn(f'no {CLOUD_TOPIC} frame within 2 s of subscribing')
        end = self.now() + secs
        last = None
        while self.now() < end:
            m = self.cloud
            if m is not None and m is not last:
                last = m
                try:
                    finder.add(m, self.T_arena(CD.cloud_frame(m), m.header.stamp))
                except TransformException:
                    pass
            time.sleep(0.05)


# ---------------------------------------------------------------- phases
def anchor(node, log, timeout=90.0):
    """Wait for the marker anchor, turning in place to find the markers."""
    t0 = node.now()
    turned = 0.0
    while node.now() - t0 < timeout:
        if node.loc_status.get('initialized') and node.pose is not None:
            x, y, th = node.pose
            node.event('anchor', f'fixed after {node.now() - t0:.0f} s: arena ({x:.2f}, {y:.2f}) '
                                 f'{math.degrees(th):.0f} deg [{A.zone_of(x, y)}]')
            return True
        if node.now() - t0 > 6.0 + 5.0 * turned:
            # 30 deg, slowly, then stand still so the localizer takes frames
            end = node.now() + math.radians(30) / 0.2
            while node.now() < end:
                node.drive(0, 0.2 / 0.6)     # cac_bot turns at ~60% of command
                time.sleep(0.02)
            node.stop(1.0)
            turned += 1
    node.event('error', 'no marker anchor')
    return False


# pile look-outs: 0.6 m short of the excavation zone (x 6.9 in the 9 m arena),
# across the middle and 1.1 m either side of it
LOOK_X = A.EXCAVATION_X0 - 0.6
LOOK_YS = (A.ARENA_Y / 2, A.ARENA_Y / 2 + 1.1, A.ARENA_Y / 2 - 1.1)


def find_pile(node, log, ys=LOOK_YS):
    """Look-out poses west of the excavation zone; returns the pile dict or None."""
    finder = PileFinder(node)
    for y in ys:
        node.face(LOOK_X, y)        # out of whatever pocket the anchor search turned into
        # one try, capped: a look-out that Nav2 cannot reach first time rarely
        # becomes reachable, and three tries cost ~120 s (2026-12-14, oversize and
        # crater_route seed 1); the next look-out is the better bet
        if not node.nav_to(LOOK_X, y, 0.0, timeout=60.0, tries=1, adjust=True):
            continue
        for yaw in (0.0, 0.6, -0.6):
            if not node.turn_clear(yaw):
                node.event('safety', f'look heading {math.degrees(yaw):.0f} deg skipped at '
                                     f'({node.pose[0]:.2f}, {node.pose[1]:.2f}): the turn would hit a mapped obstacle')
                continue
            node.align(yaw, timeout=12)
            node.stop(0.8)
            node.look_for_pile(finder, 2.0)
        r = finder.result()
        if r:
            node.event('pile', f'found: face x {r["face_x"]:.2f}, lane y {r["y"]:.2f} '
                               f'(y {r["y_span"][0]:.2f}..{r["y_span"][1]:.2f}, {r["cells"]} cells)')
            return r
        node.event('pile', f'not seen from ({LOOK_X:.1f}, {y:.1f})')
    return None


def measure_face(node, lane_y, secs=2.0):
    """Re-measure the west face on the lane, from where the rover stands facing it:
    (face x, None) or (None, why). Only the pile's cells ON the lane count -- the
    part the bucket meets. It used to compare the median y of the whole pile with
    the lane and give up past 0.3 m: from 1.15 m only part of the pile is in view,
    and after a cycle the dug lane has moved the pile's middle (2026-12-11, crowded
    and schematic seed 1: 'no face on the lane' with the face right ahead)."""
    f = PileFinder(node)
    node.look_for_pile(f, secs)
    r = f.result(min_hits=2)
    if r is None:
        return None, f'no pile in view ({f.frames} frames, {len(f.cells)} sand cells)'
    xs = [(i + 0.5) * 0.05 for i, j in r['comp'] if abs((j + 0.5) * 0.05 - lane_y) < 0.12]
    if len(xs) < 2:
        lo, hi = r['y_span']
        return None, f'pile seen at y {r["y"]:.2f} ({lo:.2f}..{hi:.2f}), none on lane {lane_y:.2f}'
    return float(np.percentile(xs, 10)), None


BACK_V = -0.22         # m/s, reversing down the dig lane (guarded by rear_clear / free_behind)


def dig(node, pile, scoops, q_dig, reach, push, log, fits=None):
    """Up to `scoops` scoops on the pile's lane. fits(scoop_s), if given, is asked
    before every scoop after the first with the last scoop's measured length; a
    False ends the dig there, so the carry still makes the deadline."""
    lane = pile['y']
    x_look = pile['face_x'] - 1.15
    if not node.nav_to(x_look, lane, 0.0):
        return 0
    node.align(0.0, timeout=10)
    done = 0
    scoop_s = None
    for k in range(scoops):
        if k > 0 and fits is not None and scoop_s is not None and not fits(scoop_s):
            node.event('dig', f'scoop {k + 1} skipped: it (~{scoop_s:.0f} s) and the carry would miss the deadline')
            break
        t_scoop = node.now()
        node.arm_to(L.TRAVEL_Q, 1.5)
        face, why = measure_face(node, lane)
        if face is None:
            # a wider view from 0.4 m further back before giving up
            x_back = node.pose[0] - 0.4
            node.straight(-0.15, lane, lambda p: p[0] <= x_back, timeout=10)
            face, why2 = measure_face(node, lane, secs=3.0)
            if face is None and node.drive_only and not pile['comp']:
                face = pile['face_x']      # --pile given and nothing built there: test the legs
                node.event('dig', f'no face seen ({why2}); drive-only: using the given face x {face:.2f}')
            if face is None:
                node.event('dig', f'scoop {k + 1}: no face on the lane ({why}; backed off: {why2})')
                break
        if face > A.ARENA_X - 0.25:
            break
        if node.drive_only:
            return drive_only_dig_stop(node, lane, face)
        x_app = face - 0.15 - reach - L.bucket_length()
        node.arm_to(L.CARRY_Q, 2.0)
        if node.pose[0] > x_app:
            node.straight(BACK_V, lane, lambda p: p[0] <= x_app, timeout=20)
        if node.straight(0.18, lane, lambda p: p[0] >= x_app, timeout=30) == 'safety':
            # stuck or tipping on the way to the face: no more scoops from this lane
            node.straight(BACK_V, lane, lambda p, x=node.pose[0]: p[0] <= x - 0.3, timeout=10)
            node.event('dig', f'approach stopped by safety at x {node.pose[0]:.2f}: digging ends')
            break
        node.arm_to(q_dig, 2.0)
        why = node.straight(0.15, lane, lambda p: p[0] + reach >= face + push, timeout=25, stall=(1.5, 0.02))
        node.arm_to(L.CARRY_Q, 2.0)
        node.straight(BACK_V, lane, lambda p: p[0] <= x_app - 0.25, timeout=15)
        node.dump()
        done += 1
        node.event('dig', f'scoop {k + 1} at face x {face:.2f}: push {why}')
        # back to the look-out spot for the next face measurement
        node.arm_to(L.TRAVEL_Q, 2.0)
        node.straight(BACK_V, lane, lambda p: p[0] <= face - 1.15, timeout=15)
        scoop_s = node.now() - t_scoop
    return done


def drive_only_dig_stop(node, lane, face):
    """--drive-only: drive the lane until the nose is face_gap short of the pile
    face, hold, back out to the look-out distance. Counts as one "scoop" so the
    cycle carries on to the berm. No arm geometry: only the chassis nose."""
    x_app = face - node.face_gap - node.nose
    if node.pose[0] > x_app:
        node.straight(BACK_V, lane, lambda p: p[0] <= x_app, timeout=20)
    if node.straight(0.18, lane, lambda p: p[0] >= x_app, timeout=30) == 'safety':
        node.straight(BACK_V, lane, lambda p, x=node.pose[0]: p[0] <= x - 0.3, timeout=10)
        node.event('dig', f'drive-only: approach stopped by safety at x {node.pose[0]:.2f}')
        return 0
    node.event('dig', f'drive-only: nose at x {node.pose[0] + node.nose:.2f}, '
                      f'{face - node.pose[0] - node.nose:.2f} m short of the face x {face:.2f}')
    node.sleep(2.0)
    node.straight(-0.15, lane, lambda p: p[0] <= face - 1.15, timeout=15)
    return 1


def carry_and_unload(node, strip_y, log):
    node.arm_to(L.TRAVEL_Q, 2.0)
    # back off the pile before Nav2 turns round
    x0 = node.pose[0]
    node.straight(-0.15, node.pose[1], lambda p: p[0] <= x0 - 0.3, timeout=8)
    # the approach is 0.70 m east of where the drop line meets the berm centre
    # (x 2.35 for the diagram's berm at X 1 m), so it moves with the berm given on the day
    x_stop = A.BERM_CENTRE[0] + CM.gate_reach() + CM.GATE_DROP
    if node.drive_only:
        # heading west, so the nose is at x - nose: stop it berm_gap east of the
        # berm target's east edge (BERM_TARGET = x0, x1, y0, y1)
        x_stop = A.BERM_TARGET[1] + node.berm_gap + node.nose
    if not node.nav_to(x_stop + 0.70, strip_y, math.pi, timeout=240):
        return False
    node.align(math.pi, timeout=15)
    for attempt in range(2):
        if node.straight(0.15, strip_y, lambda p: p[0] <= x_stop, timeout=40, heading=math.pi) != 'safety':
            break
        # stuck on the run-in (berm material under the wheels): back out, try once more
        xb = node.pose[0] + 0.3
        node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=8, heading=math.pi)
    if node.drive_only:
        node.event('unload', f'drive-only: at ({node.pose[0]:.2f}, {node.pose[1]:.2f}), nose x '
                             f'{node.pose[0] - node.nose:.2f}, berm edge x {A.BERM_TARGET[1]:.2f}; pause')
        node.sleep(3.0)
        xb = node.pose[0] + 0.35
        node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=10, heading=math.pi)
        return True
    node.event('unload', f'at ({node.pose[0]:.2f}, {node.pose[1]:.2f}), drop line x '
                         f'{node.pose[0] - CM.gate_reach() - CM.GATE_DROP:.2f}')
    node.gate = L.GATE_OPEN
    node.sleep(2.0)
    x_open = node.pose[0]
    for k in range(6):
        node.agitate(reps=CM.AGITATE_REPS, toward=1)
        if k % 2 == 1 and node.pose[0] - x_open < CM.FRONT_SPREAD - CM.UNLOAD_STEP:
            xh = node.pose[0] + CM.UNLOAD_STEP
            node.straight(-0.08, strip_y, lambda p: p[0] >= xh, timeout=5, heading=math.pi)
        node.sleep(0.8)
    node.gate = 0.0
    node.sleep(1.5)
    # clear of the load before turning
    xb = node.pose[0] + 0.35
    node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=10, heading=math.pi)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cycles', type=int, default=2)
    ap.add_argument('--scoops', type=int, default=2, help='scoops per cycle')
    ap.add_argument('--time-limit', type=float, default=600.0, help='run time, s (prelims 10 min)')
    ap.add_argument('--deadline', type=float, default=580.0,
                    help='s; plan every cycle and scoop to END by this (margin under --time-limit '
                         'for the sim-vs-real speed and the last dump)')
    ap.add_argument('--scoop-margin', type=float, default=10.0,
                    help='s kept spare when a later scoop is weighed against the deadline')
    ap.add_argument('--cycle-estimate', type=float, default=220.0,
                    help='s; the least time left for another cycle (the measured length of the '
                         'last one, + --cycle-margin, counts if longer)')
    ap.add_argument('--cycle-margin', type=float, default=25.0,
                    help='s added to the last cycle\'s measured length before starting another')
    ap.add_argument('--unload-strips', default='0,0.30')
    ap.add_argument('--push', type=float, default=0.03)
    ap.add_argument('--real', action='store_true', help='wall clock (the real rover), not /clock')
    ap.add_argument('--drive-only', action='store_true', help='no arm or gate (see the docstring)')
    ap.add_argument('--nose', type=float, default=0.24,
                    help='--drive-only: m, base_footprint to the front-most point of the chassis')
    ap.add_argument('--face-gap', type=float, default=0.30,
                    help='--drive-only: m, nose to the pile face at the dig stop')
    ap.add_argument('--berm-gap', type=float, default=0.10,
                    help='--drive-only: m, nose short of the berm target\'s near edge at the unload stop')
    ap.add_argument('--pile', default='', metavar='X,Y', help='skip the pile search: face x, lane y (arena)')
    args = ap.parse_args()
    if args.drive_only:
        q_dig = reach = None        # no arm: drive_only_dig_stop() uses the chassis nose
    else:
        L.use_model('cac_bot', 'front')
        q_dig, reach = L.dig_geometry(L.FLOOR_DEPTH)
    offs = [float(v) for v in args.unload_strips.split(',')]

    rclpy.init()
    node = AutoLoader(sim_time=not args.real, drive_only=args.drive_only)
    node.nose, node.face_gap, node.berm_gap = args.nose, args.face_gap, args.berm_gap
    if args.drive_only:
        # no arm: the body box ends at the chassis nose, not the folded arm's 0.50 m
        # (turn_clear skipped look headings in the clear, 2026-12-19 random 42)
        node.BODY_F = args.nose
    # Single-threaded: every callback here is short (TF, the cloud, timers, action
    # futures the main thread polls), and rclpy's MultiThreadedExecutor costs far
    # more just to dispatch: measured 2026-12-11 against a running sim (~500 Hz
    # /clock + TF), the same node took 108% of a core with it and 19% without.
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except (rclpy.executors.ExternalShutdownException, KeyboardInterrupt):
            pass                    # shutdown: main() reports it
    threading.Thread(target=spin, daemon=True).start()
    log = node.get_logger().info
    while node.now() == 0:
        time.sleep(0.1)
    node.t0 = node.now()
    node.set_state('ANCHOR')
    ok = anchor(node, log)
    if ok:
        node.arm_to(L.TRAVEL_Q, 2.0)
        node.set_state('FIND_PILE')
        if args.pile:
            fx, fy = (float(v) for v in args.pile.split(','))
            pile = {'face_x': fx, 'y': fy, 'y_span': [fy, fy], 'cells': 0, 'comp': []}
            node.event('pile', f'given: face x {fx:.2f}, lane y {fy:.2f}')
        else:
            pile = find_pile(node, log)
        ok = pile is not None
    k = 0
    last = None             # (cycle length s, s per scoop) of the last cycle, measured
    carry_s = None          # s, CARRY start -> unloaded, of the last cycle
    while ok and k < args.cycles:
        left = args.deadline - (node.now() - node.t0)
        scoops = args.scoops
        if k > 0:
            # Start another cycle only if it can END inside the time limit: a fixed
            # 220 s let cycle 2 start with 266 s left and take 272 (finished at 606 s,
            # random seed 1, 2026-12-14). If a full cycle will not fit, one with fewer
            # scoops may (each scoop ~40 s).
            need = max(args.cycle_estimate, last[0] + args.cycle_margin)
            while scoops > 1 and left < need:
                scoops -= 1
                need -= last[1]
            if left < need:
                node.event('cycle', f'{left:.0f} s left < {need:.0f} needed: no cycle {k + 1}')
                break
            if scoops < args.scoops:
                node.event('cycle', f'{left:.0f} s left: cycle {k + 1} with {scoops} scoop(s), needs ~{need:.0f} s')
        node.cycle = k + 1
        node.set_state('DIG')
        t_cyc = node.now()

        def fits(scoop_s):
            # carry + unload as measured on the last cycle; unknown on cycle 1, which always digs in full
            if carry_s is None:
                return True
            return args.deadline - (node.now() - node.t0) >= scoop_s + carry_s + args.scoop_margin

        n = dig(node, pile, scoops, q_dig, reach, args.push, log, fits)
        dig_s = node.now() - t_cyc
        if n == 0 and args.deadline - (node.now() - node.t0) > args.cycle_estimate:
            # the lane is dug out or the pile was misjudged: look again (from the
            # look-out nearest the old lane first) and try once more
            node.arm_to(L.TRAVEL_Q, 2.0)
            near = sorted(LOOK_YS, key=lambda y: abs(y - pile['y']))
            again = find_pile(node, log, ys=near)
            if again is not None:
                pile = again
                n = dig(node, pile, args.scoops, q_dig, reach, args.push, log, fits)
        if n == 0:
            node.event('cycle', f'cycle {k + 1}: nothing dug')
            break
        node.set_state('CARRY')
        t_carry = node.now()
        strip = A.BERM_CENTRE[1] + offs[min(k, len(offs) - 1)]
        if not carry_and_unload(node, strip, log):
            node.event('cycle', f'cycle {k + 1}: carry failed')
            break
        node.cycles_done = k + 1
        carry_s = node.now() - t_carry
        # per scoop ~ the dig phase over (scoops + the approach, about one scoop's time)
        last = (node.now() - t_cyc, dig_s / (n + 1))
        node.event('cycle', f'cycle {k + 1} done at {node.now() - node.t0:.0f} s '
                            f'(took {last[0]:.0f} s, ~{last[1]:.0f} s a scoop, carry + unload {carry_s:.0f} s)')
        k += 1
    node.arm_to(L.TRAVEL_Q, 2.0)
    node.stop()
    node.set_state('DONE' if k > 0 else 'FAILED')
    node.publish_status()
    time.sleep(1.5)
    ex.shutdown()
    rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException, RuntimeError) as e:
        # Ctrl-C / launch shutdown: rclpy has already invalidated the context, so
        # nothing more can be published; rover_bridge.py stops the wheels once
        # /cmd_vel has been quiet for its cmd_timeout (0.5 s)
        if not isinstance(e, KeyboardInterrupt) and 'context' not in str(e):
            raise
        print('autonomous_mission: stopped (shutdown)', flush=True)
