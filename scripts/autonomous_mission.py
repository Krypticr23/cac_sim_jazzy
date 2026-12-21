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
    --arm servo    the 4-servo arm robot (BOT_URDF 2026-12-20; cac_bot arm:=servo,
                   launch/autonomy.launch.py arm:=servo). Arm moves are bot_arm
                   pose names sent to its servo_driver on /arm/pose, the same
                   as on the real robot, routed only along moves its collision
                   check passes (SERVO_ROUTES). Per scoop: carry, dig (collector
                   floor 15 mm under grade), push, curl, raise, carry, then the
                   over-the-shoulder dump: lift, pour, lift, carry, IN PLACE
                   (the arm is clear of the pile), --curls times per stop,
                   each pushing --curl-step further, then back off. The collector
                   is on the right front corner, so the rover drives the lane
                   offset by its y; reach and lane offset come from bot_arm's FK.
                   It DRIVES TUCKED (bot_arm pose tuck: inside the chassis
                   width; Nav2 footprint cac_bot_servo) and unloads with the arm
                   in lift (tuck is in the gate's stream).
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
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A                # noqa: E402
import competition_mission as CM        # noqa: E402  (unload constants, gate_reach)
import loader_mission as L              # noqa: E402
import crater_detector as CD     # noqa: E402  (cloud_frame)
from loader_mission import clamp, wrap  # noqa: E402

# --arm servo: bot_arm pose moves its servo_driver accepts (path-checked against
# the chassis, the ground and the arm itself; servo_dig_demo.py drove all of them).
# Others are refused (stow -> dig drags the teeth, stow -> carry hits the arm), so
# arm_to() goes the shortest way through these. dig -> carry goes through curl
# (wrist up in place: the floor comes up under the load) and raise: the scoop.
SERVO_ROUTES = {'stow': ['lift'], 'lift': ['carry', 'pour', 'stow', 'tuck'], 'carry': ['dig', 'lift', 'tuck'],
                'dig': ['curl'], 'curl': ['raise'], 'raise': ['carry'], 'pour': ['lift'],
                'tuck': ['carry', 'lift', 'stow']}


def servo_route(a, b):
    """Pose names from a (exclusive) to b, or None."""
    prev, todo = {a: None}, [a]
    while todo:
        n = todo.pop(0)
        if n == b:
            out = []
            while n != a:
                out.append(n)
                n = prev[n]
            return out[::-1]
        for m in SERVO_ROUTES.get(n, []):
            if m not in prev:
                prev[m] = n
                todo.append(m)
    return None


def servo_geometry():
    """(reach, length, lane_off, front): collector back wall and teeth ahead of
    base_footprint in the dig pose (reach, teeth - back wall), its centre's y (the
    rover drives lane - lane_off), and the arm's front-most x tucked (driving), from
    bot_arm's model (its URDF and servos.yaml poses)."""
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    sys.path.insert(0, os.path.join(get_package_prefix('bot_arm'), 'lib', 'bot_arm'))
    import arm_model                    # noqa: E402
    import servo_lib                    # noqa: E402
    share = get_package_share_directory('bot_arm')
    m = arm_model.ArmModel(os.path.join(share, 'urdf', 'bot.urdf'), os.path.join(share, 'meshes'))
    poses = servo_lib.load_config()['poses']

    def fp(T, p):                       # collector frame point -> base_footprint (CAD +y forward)
        x, y, z = (T @ np.array([*p, 1.0]))[:3]
        return y, -x, z + 0.15
    Ts = m.fk({j: math.radians(float(v)) for j, v in poses['dig'].items()})
    back = fp(Ts['collector_1'], (0.031, -0.0265, -0.040))    # tray: back wall, mid-width
    teeth = fp(Ts['collector_1'], (0.121, -0.0265, -0.029))
    Tc = m.fk({j: math.radians(float(v)) for j, v in poses['tuck'].items()})
    front = max(float(np.max(m._transform(Tc[ln], p)[:, 1])) for ln, p in m.arm_pts.items())
    return back[0], teeth[0] - back[0], back[1], front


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

    def __init__(self, sim_time=True, drive_only=False, servo=False):
        super().__init__(sim_time)
        self.drive_only = drive_only
        self.servo = servo
        # arm "angles" dig() and the carry use: lift radians (CAD arm) or bot_arm pose names
        # servo: drive TUCKED (inside the chassis width), look at and work the pile in carry
        self.TRAVEL, self.CARRY = (('tuck', 'carry') if servo else (L.TRAVEL_Q, L.CARRY_Q))
        self.LOOK = self.CARRY if servo else self.TRAVEL
        self.bucket_len = None if servo else (L.bucket_length() if not drive_only else None)
        self.lane_off = 0.0
        self.curls, self.curl_step = 1, 0.05     # servo: curl-dumps per dig stop, m further each
        if servo:
            self.destroy_publisher(self.lift_pub)       # no lift joint: the servos go via bot_arm
            self.q = 'stow'                             # the sim's controllers start the arm there
            self.arm_status = {}
            self.pose_pub = self.create_publisher(String, '/arm/pose', 10)
            self.create_subscription(String, '/arm/status', self.on_arm_status, 10)
            from ament_index_python.packages import get_package_prefix
            sys.path.insert(0, os.path.join(get_package_prefix('bot_arm'), 'lib', 'bot_arm'))
            import servo_lib            # noqa: E402
            self.servo_poses = {k: {j: float(v) for j, v in p.items()}
                                for k, p in servo_lib.load_config()['poses'].items()}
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
        self.planner_params = self.create_client(SetParameters, '/planner_server/set_parameters')
        self.status_pub = self.create_publisher(String, '/mission/status', 10)
        self.slam_pause = self.create_client(Empty, '/rtabmap/pause')
        self.slam_resume = self.create_client(Empty, '/rtabmap/resume')
        self.crater_pause = self.create_publisher(
            Bool, '/crater/pause', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                              durability=DurabilityPolicy.TRANSIENT_LOCAL))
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
        self.time_limit = None      # s after t0: everything stops (main sets it)
        self.dumping = False        # an unload under way may finish after the buzzer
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
        # Sides too, for a body with parts sticking out (SIDE_PROBES: the servo arm on the
        # front right, the chassis flanks). A point counts only where it is NOT already on a
        # lethal cell at d 0: the collector backs out of the pile it is in. 2026-12-20,
        # random 3: the back-off after unloading swept the arm 0.10 m into a boulder beside it.
        side = [(bx, by) for bx, by in (self.SIDE_PROBES if self.side_probes_on else [])
                if not lethal(x + c * bx - s_ * by, y + s_ * bx + c * by)]
        for d in np.arange(0.0, max_d + 1e-6, 0.05):
            bx = self.REAR - 0.05 - d               # body x of the probe line, behind the rear
            for fy in np.linspace(-self.HALF_W, self.HALF_W, 7):
                if lethal(x + c * bx - s_ * fy, y + s_ * bx + c * fy):
                    self.blocked_at = (x + c * bx - s_ * fy, y + s_ * bx + c * fy, 'rear')
                    return max(0.0, d - 0.10)
            for px, py in side:
                if lethal(x + c * (px - d) - s_ * py, y + s_ * (px - d) + c * py):
                    self.blocked_at = (x + c * (px - d) - s_ * py, y + s_ * (px - d) + c * py, f'side ({px:.2f}, {py:.2f})')
                    return max(0.0, d - 0.10)
        return max_d

    SIDE_PROBES = []    # (x, y) body points checked along a reverse; main() fills them for --arm servo
    # Off at the pile: backing out of it, the flanks and the arm side lie in its spread
    # cubes, lethal cells the raised arm and the wheels clear (2026-12-20, crater_route 2 and
    # schematic 3 refused every back-off from the dig). dig() turns them off, the carry on.
    side_probes_on = True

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

    def clear_goal(self, x, y, yaw, lethal=None, reach=0.8, cands=None, margin=None):
        """(x, y), or the nearest pose within `reach` m (same heading, inside the arena)
        whose body box is clear (spot_clear). None if no such pose. The costmap not
        being available leaves the goal as it is. 2026-12-19, random 42: the first pile
        look-out (6.90, 2.50) put the rover's side 0.0 m from boulder 5 (6.98, 2.29), and
        Nav2 rubbed past it chasing a goal the body could not reach."""
        lethal = lethal or self.lethal_probe()
        if lethal is None or self.spot_clear(x, y, yaw, lethal, margin):
            return x, y
        if cands is None:
            cands = sorted(((dx, dy) for dx in np.arange(-reach, reach + 1e-6, 0.1)
                            for dy in np.arange(-reach, reach + 1e-6, 0.1)
                            if 0 < math.hypot(dx, dy) <= reach + 1e-6),
                           key=lambda d: math.hypot(*d))
        for dx, dy in cands:
            gx, gy = x + dx, y + dy
            if not (0.5 <= gx <= A.ARENA_X - 0.5 and 0.5 <= gy <= A.ARENA_Y - 0.5):
                continue
            if self.spot_clear(gx, gy, yaw, lethal, margin):
                return float(gx), float(gy)
        return None

    def time_over(self):
        return (self.time_limit is not None and self.t0 is not None and not self.dumping
                and self.now() - self.t0 >= self.time_limit)

    def check_time(self):
        """Raise TimeUp once the time limit has passed (not during an unload: the rules let
        a dump already under way finish). 2026-12-22, random 1 with cycles uncapped: a third
        cycle's dig approach dragged on and the rover was still driving at 634 s of 600."""
        if self.time_over():
            raise TimeUp()

    def straight(self, v, lane_y, until, timeout=30, stall=None, heading=0.0):
        until = self._timed(until)
        return self._straight(v, lane_y, until, timeout, stall, heading)

    def _timed(self, until):
        return lambda p: (self.check_time(), until(p))[1]   # noqa: E731

    def _straight(self, v, lane_y, until, timeout=30, stall=None, heading=0.0):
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
                b = getattr(self, 'blocked_at', None)
                self.event('safety', f'no reverse at ({self.pose[0]:.2f}, {self.pose[1]:.2f}): '
                                     f'obstacle right behind'
                                     + (f' (lethal cell at ({b[0]:.2f}, {b[1]:.2f}), {b[2]} probe)' if b else ''))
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

    def send_arm(self):
        if getattr(self, 'servo', False):            # the gate only; the servos go via bot_arm
            self.gate_pub.publish(Float64(data=self.gate))
            return
        super().send_arm()

    def on_arm_status(self, m):
        self.arm_status = json.loads(m.data)

    def arm_to(self, q, secs):
        if self.drive_only:         # no arm on the link: nothing to wait for
            self.q = q
            return
        if self.servo:
            return self.servo_to(q)
        super().arm_to(q, secs)

    SERVO_SETTLE = 0.4      # s after a no-feedback servo's command reaches the pose

    def servo_to(self, name, timeout=40.0):
        """bot_arm pose `name`, through SERVO_ROUTES, each hop sent to servo_driver
        and waited for until the measured angles are within 4 deg. False if a move
        is refused or a hop times out (the arm stays where it got to).

        Real hobby servos report nothing back: servo_driver's /arm/status then has no
        'measured', only 'deg', its own slewed command (max_speed_dps). There the hop is
        done when that command has reached the pose, plus SERVO_SETTLE s for the horn to
        catch up. (Waiting for 'measured' made every real hop sit out its whole timeout,
        40 s, found 2026-12-21 before the first run on the robot.)"""
        if name == self.q:
            return True
        hops = servo_route(self.q, name)
        if hops is None:
            self.event('arm', f'no checked route {self.q} -> {name}')
            return False
        for hop in hops:
            want = self.servo_poses[hop]
            t0, sent, ok = self.now(), -1e9, False
            # dig: the collector comes to rest ON the material, short of the pose (it is a
            # floor-on-grade pose): that is the dig, not a fault. 2026-12-20: curl 2 sat
            # 12 deg up on the pile and the full 40 s went by waiting.
            # Only with feedback (the sim): a no-feedback servo's command always arrives, and
            # carry -> dig took 8.6 s at 30 deg/s on the bench, past 8 s (2026-12-21).
            limit = 8.0 if hop == 'dig' and 'measured' in self.arm_status else timeout
            while self.now() - t0 < limit:
                st = self.arm_status
                feedback = 'measured' in st
                tgt = st.get('target', {})
                meas = st['measured'] if feedback else st.get('deg', {})
                tol = 4.0 if feedback else 0.5
                at_tgt = all(abs(tgt.get(j, 1e9) - v) < 0.5 for j, v in want.items())
                if not at_tgt and self.now() - sent > 1.0:
                    self.pose_pub.publish(String(data=hop))       # resend until accepted
                    sent = self.now()
                if f'pose {hop}:' in st.get('error', '') and sent > t0:
                    self.event('arm', f'{self.q} -> {hop} refused: {st["error"]}')
                    return False
                if at_tgt and all(abs(meas.get(j, 1e9) - v) < tol for j, v in want.items()):
                    ok = True
                    if not feedback:
                        self.sleep(self.SERVO_SETTLE)
                    break
                time.sleep(0.05)
            if not ok and hop == 'dig':
                self.event('arm', f'dig: collector resting on material at shoulder '
                                  f'{meas.get("arm_shoulder")} deg')
            elif not ok:
                self.event('arm', f'{self.q} -> {hop}: not reached in {limit:.0f} s '
                                  f'({"measured" if feedback else "commanded"} {meas})')
            self.q = hop
            self.sleep(0.3)
        return True

    def dump(self):
        if self.drive_only:
            self.event('dig', 'drive-only: no dump')
            return
        if self.servo:
            # over the shoulder: teeth up over the hopper, roll upside down, back
            for p in ('lift', 'pour'):
                self.arm_to(p, 0)
            self.sleep(2.0)
            for p in ('lift', 'carry'):
                self.arm_to(p, 0)
            return
        super().dump()

    def slam(self, run):
        """Pause / resume RTAB-Map (its map -> odom stays published while paused), and
        the crater detector with it (crater_detector.py /crater/pause)."""
        self.crater_pause.publish(Bool(data=not run))
        cli = self.slam_resume if run else self.slam_pause
        if not cli.wait_for_service(timeout_sec=2.0):
            self.event('slam', f'/rtabmap/{"resume" if run else "pause"} not available')
            return
        fut = cli.call_async(Empty.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        self.event('slam', 'mapping resumed' if run else 'mapping paused for the dig')

    def jumps(self):
        """Localisation jumps so far (safety_monitor's map + anchor jump counts)."""
        return self.safety.get('map_jumps', 0) + self.safety.get('anchor_jumps', 0)

    def on_loc(self, m):
        self.loc_status = json.loads(m.data)

    def on_safety(self, m):
        s, now = json.loads(m.data), self.now()
        old = self.safety
        if s.get('stuck') and not old.get('stuck'):
            self.stuck_since = now
            self.event('safety', f'stuck ({s["stuck"]}): wheels {s.get("wheel_m")} m, seen ({s.get("motion_source", "scan")}) {s.get("scan_m")} m')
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
            return f'stuck ({s["stuck"]}: wheels {s.get("wheel_m")} m, seen ({s.get("motion_source", "scan")}) {s.get("scan_m")} m)'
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
    def set_allow_unknown(self, on, wait=15.0):
        """Smac's allow_unknown at run time (it takes it as a dynamic parameter). True if set.
        The planner RE-INITIALISES on this change (rebuilds its heuristic lookup table), so the
        reply can take several seconds. 2026-12-22: the old 3 s wait gave up in 9 of 10 sim
        runs while the change still went through: the mission then skipped its fallback and
        left the planner on mapped-ground-only, and every carry plan from the dig spot failed
        ("no valid path") until the map filled in; 3 of 6 random_1 runs failed the carry."""
        if not self.planner_params.wait_for_service(timeout_sec=2.0):
            return False
        req = SetParameters.Request()
        req.parameters = [Parameter(name='GridBased.allow_unknown', value=ParameterValue(
            type=ParameterType.PARAMETER_BOOL, bool_value=bool(on)))]
        fut = self.planner_params.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < wait:
            time.sleep(0.02)
        ok = fut.done() and fut.result() is not None and all(r.successful for r in fut.result().results)
        if not ok:
            self.event('nav', f'could not set planner allow_unknown {on}')
        return ok

    def nav_to(self, x, y, yaw, timeout=150.0, tries=3, adjust=False, known_only=False, near=0.25,
               margin=None):
        """nav_to_ (below). known_only=True plans over MAPPED cells only (Smac allow_unknown
        off) and falls back to crossing unknown ground if no such path exists. For the carry
        back to the berm, whose way out has been driven: a shortcut over unseen ground ends in
        dead ends found late (2026-12-20 servo runs, slalom/dense)."""
        if not known_only:
            return self.nav_to_(x, y, yaw, timeout, tries, adjust, near=near, margin=margin)
        if not self.set_allow_unknown(False):
            # no answer is not "not set": put it back before planning anywhere
            self.set_allow_unknown(True)
            return self.nav_to_(x, y, yaw, timeout, tries, adjust, near=near, margin=margin)
        try:
            self.event('nav', f'to ({x:.2f}, {y:.2f}) over mapped ground only')
            if self.nav_to_(x, y, yaw, timeout, 1, adjust, plan_fail_quits=True, near=near, margin=margin):
                return True
            self.event('nav', 'no path over mapped ground: allowing unknown cells again')
        finally:
            self.set_allow_unknown(True)
        return self.nav_to_(x, y, yaw, timeout, tries, adjust, near=near, margin=margin)

    def nav_to_(self, x, y, yaw, timeout=150.0, tries=3, adjust=False, plan_fail_quits=False,
                near=0.25, margin=None):
        """Nav2 to the base_footprint pose (x, y, yaw) in the arena. The goal is
        sent in map (Nav2's global frame) as the pivot_link pose, which is what
        Nav2 steers. Returns True on success.

        adjust=True (or a list of (dx, dy) offsets to try, nearest-preferred first),
        for goals that only need to be NEAR a spot (the pile look-outs, the berm approach):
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
                g2 = self.clear_goal(x0, y0, yaw, cands=None if adjust is True else adjust, margin=margin)
                if g2 is None:
                    self.event('nav', f'goal ({x0:.2f}, {y0:.2f}) blocked by mapped obstacles, '
                                      f'no clear pose nearby')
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
                if self.time_over():
                    gh.cancel_goal_async()
                    raise TimeUp()
                if adjust and moves < 4 and self.now() - t_check > 2.0:
                    t_check = self.now()
                    lethal = self.lethal_probe()
                    if lethal is not None and not self.spot_clear(x, y, yaw, lethal, margin):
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
                # near: how close counts (0.25 m default; the pile look-outs only need
                # a view and take more, 2026-12-21 slalom 1: stalled 0.35 m short)
                if math.hypot(self.pose[0] - x, self.pose[1] - y) < near:
                    t_near = t_near or self.now()
                    if self.now() - t_near > 3.0:
                        gh.cancel_goal_async()
                        arrived = True
                        break
                else:
                    t_near = None
                time.sleep(0.1)
            if not rf.done():
                # a goal just cancelled: let Nav2 finish it before the next one goes out.
                # 2026-12-20, dense 2: a retarget sent the new goal while bt_navigator was
                # still aborting the old one, and its result came back 0.15 s later as a
                # failure with error code 0, ending the look-out.
                tc = time.monotonic()
                while not rf.done() and time.monotonic() - tc < 5.0:
                    time.sleep(0.05)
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
            if plan_fail_quits and 200 <= code < 300:
                return False        # a planner failure: the caller may plan differently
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
LOOK_NEAR = 0.8        # m: a look-out leg that failed this close still looks (find_pile)


def find_pile(node, log, ys=LOOK_YS):
    """Look-out poses west of the excavation zone; returns the pile dict or None."""
    finder = PileFinder(node)
    for y in ys:
        node.face(LOOK_X, y)        # out of whatever pocket the anchor search turned into
        # Two tries of 75 s (was one of 60 s, 2026-12-14: three tries cost ~120 s).
        # With the servo bot most look-out failures were RPP 'collision ahead' stalls
        # next to the spot, after which Nav2 gives up (2026-12-21 servo suites r6/r8,
        # slalom 1: 0.35 m short). A look-out only needs a view of the pile, so 0.45 m
        # counts as there, and a failed leg that ended within LOOK_NEAR looks anyway.
        if not node.nav_to(LOOK_X, y, 0.0, timeout=75.0, tries=2, adjust=True, near=0.45):
            d = math.hypot(node.pose[0] - LOOK_X, node.pose[1] - y)
            if d > LOOK_NEAR:
                continue
            node.event('nav', f'look-out ({LOOK_X:.2f}, {y:.2f}) not reached, '
                              f'{d:.2f} m short: looking from here')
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


class TimeUp(Exception):
    """The run's time limit passed (raised from the drive and Nav2 loops, caught in main)."""


BACK_V = -0.22         # m/s, reversing down the dig lane (guarded by rear_clear / free_behind)


def dig(node, pile, scoops, q_dig, reach, push, log, fits=None):
    """Up to `scoops` scoops on the pile's lane. fits(scoop_s), if given, is asked
    before every scoop after the first with the last scoop's measured length; a
    False ends the dig there, so the carry still makes the deadline."""
    node.side_probes_on = False         # see AutoLoader.side_probes_on
    try:
        return _dig(node, pile, scoops, q_dig, reach, push, log, fits)
    finally:
        node.side_probes_on = True
        if node.servo:
            node.slam(True)


def _dig(node, pile, scoops, q_dig, reach, push, log, fits=None):
    lane = pile['y']
    drive = lane - node.lane_off      # servo arm: the rover's lane, collector centred on the pile's
    x_look = pile['face_x'] - 1.15
    if not node.nav_to(x_look, drive, 0.0):
        return 0
    node.align(0.0, timeout=10)
    if node.servo:
        # SLAM off while working the pile: the scene changes under the camera (cubes moving,
        # the face cut back) and wheel + gyro odometry carries the <1 m of moves. 2026-12-20,
        # random 2: mid-dig, a FALSE loop closure (node 394 -> 113: 0.06 m by the link, 3.84 m
        # by odometry) jumped map -> odom 3.89 m and the rover drove off the arena edge.
        node.slam(False)
    done = 0
    scoop_s = None
    # Pile coordinates are only good in the frame they were measured in. 2026-12-20,
    # random 3: a 0.96 m map jump after scoop 1, then the 'look-out' (face - 1.15 from
    # before the jump) was really AT the pile and scoop 2 drove through it, past the
    # arena edge and tipped 49 deg. A jump ends digging on this lane; main() looks for
    # the pile again before the next dig.
    j0 = node.jumps()
    for k in range(scoops):
        if node.jumps() > j0:
            node.event('dig', f'localisation jumped: digging on this lane ends (scoop {k + 1} not started)')
            break
        if k > 0 and fits is not None and scoop_s is not None and not fits(scoop_s):
            node.event('dig', f'scoop {k + 1} skipped: it (~{scoop_s:.0f} s) and the carry would miss the deadline')
            break
        t_scoop = node.now()
        node.arm_to(node.LOOK, 1.5)
        face, why = measure_face(node, lane)
        if face is None:
            # a wider view from 0.4 m further back before giving up
            x_back = node.pose[0] - 0.4
            node.straight(-0.15, drive, lambda p: p[0] <= x_back, timeout=10)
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
        x_app = face - 0.15 - reach - node.bucket_len
        node.arm_to(node.CARRY, 2.0)
        if node.pose[0] > x_app:
            node.straight(BACK_V, drive, lambda p: p[0] <= x_app, timeout=20)
        if node.straight(0.18, drive, lambda p: p[0] >= x_app, timeout=30) == 'safety':
            # stuck or tipping on the way to the face: no more scoops from this lane
            node.straight(BACK_V, drive, lambda p, x=node.pose[0]: p[0] <= x - 0.3, timeout=10)
            node.event('dig', f'approach stopped by safety at x {node.pose[0]:.2f}: digging ends')
            break
        node.arm_to(q_dig, 2.0)
        why = node.straight(0.15, drive, lambda p: p[0] + reach >= face + push, timeout=25, stall=(1.5, 0.02))
        node.arm_to(node.CARRY, 2.0)        # servo: dig -> curl -> carry
        if node.servo:
            # dump where it stands, then move: the curl leaves the collector at z >= 0.30
            # (over the 0.16 m pile) and the dump goes back over the shoulder, away from it.
            # --curls times per stop, each one pushing curl_step further into the pile.
            node.dump()
            for c in range(1, node.curls):
                if node.jumps() > j0:
                    node.event('dig', f'localisation jumped: curl {c + 1} not done')
                    break
                node.arm_to(q_dig, 0)
                why = node.straight(0.15, drive, lambda p, c=c: p[0] + reach >= face + push + c * node.curl_step,
                                    timeout=15, stall=(1.5, 0.02))
                node.arm_to(node.CARRY, 0)
                node.dump()
                node.event('dig', f'scoop {k + 1}, curl {c + 1}/{node.curls}: push {why}')
            # relative, not x_app: still right if the frame jumped meanwhile
            xb = node.pose[0] - (0.40 + node.curl_step * (node.curls - 1))
            node.straight(BACK_V, drive, lambda p: p[0] <= xb, timeout=15)
        else:
            # the CAD bucket dumps over the FRONT: clear of the pile first
            node.straight(BACK_V, drive, lambda p: p[0] <= x_app - 0.25, timeout=15)
            node.dump()
        done += 1
        node.event('dig', f'scoop {k + 1} at face x {face:.2f}: push {why}')
        # back to the look-out spot for the next face measurement (unless the frame jumped)
        node.arm_to(node.LOOK, 2.0)
        if node.jumps() > j0:
            continue                    # the top of the loop ends the dig
        node.straight(BACK_V, drive, lambda p: p[0] <= face - 1.15, timeout=15)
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
    node.arm_to(node.TRAVEL, 2.0)
    # back off the pile before Nav2 turns round (side probes off: still in its spread)
    x0 = node.pose[0]
    node.side_probes_on = False
    node.straight(-0.15, node.pose[1], lambda p: p[0] <= x0 - 0.3, timeout=8)
    # Nav2 will not plan from a footprint on mapped (lethal) cells: "Start occupied" on every
    # try, and its costmap clearing cannot help, the cells are in the map itself (the pile's
    # spread by the dig lane). 2026-12-22, random 1: the carry failed that way 3 times in a
    # row. Back further down the lane, a step at a time, until the body box is clear.
    for _ in range(4):
        lethal = node.lethal_probe()
        if lethal is None or node.spot_clear(*node.pose, lethal, margin=0.0):
            break
        room = node.free_behind(max_d=0.3)
        if not room or room < 0.05:
            break
        x1 = node.pose[0]
        node.event('carry', f'body on mapped cells at ({node.pose[0]:.2f}, {node.pose[1]:.2f}): '
                            f'backing {room:.2f} m more before planning')
        node.straight(-0.15, node.pose[1], lambda p, x1=x1, d=room: p[0] <= x1 - d, timeout=6)
    node.side_probes_on = True
    # the approach is 0.70 m east of where the drop line meets the berm centre
    # (x 2.35 for the diagram's berm at X 1 m), so it moves with the berm given on the day
    x_stop = A.BERM_CENTRE[0] + CM.gate_reach() + CM.GATE_DROP
    if node.drive_only:
        # heading west, so the nose is at x - nose: stop it berm_gap east of the
        # berm target's east edge (BERM_TARGET = x0, x1, y0, y1)
        x_stop = A.BERM_TARGET[1] + node.berm_gap + node.nose
    # The approach only needs to be near the strip lane, east of the stop: if a mapped
    # obstacle touches the body there, try other spots, nearest first: east (longer
    # run-in), west (down to a 0.3 m run-in), and up to 0.4 m off the lane (the straight
    # run-in steers back onto it). 2026-12-20 servo runs: RPP 'collision ahead' near the
    # fixed approach (2.04, 0.75) failed carries. 2026-12-21, slalom 1: east-only spots
    # all ran into boulders (2.83, 0.49) and (2.83, 1.31), mapped ~0.25 m wide; with
    # 0.10 m from the body to the nearest mapped cell the 0.12 m goal margin refused the
    # approach itself. Margin 0.06 here: the last metre is a slow straight run.
    berm_cands = sorted(((round(dx, 2), dy) for dx in np.arange(-0.4, 0.81, 0.1)
                         for dy in (0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.4, 0.4)
                         if (abs(dx) > 1e-6 or dy) and (dx >= 0 or abs(dy) <= 0.2)),
                        key=lambda d: abs(d[0]) + 2 * abs(d[1]))
    if not node.nav_to(x_stop + 0.70, strip_y, math.pi, timeout=240, adjust=berm_cands,
                       known_only=True, margin=0.06):
        return False
    node.align(math.pi, timeout=15)
    for attempt in range(2):
        if node.straight(0.15, strip_y, lambda p: p[0] <= x_stop, timeout=40, heading=math.pi) != 'safety':
            break
        # stuck on the run-in (berm material under the wheels): back out, try once more
        xb = node.pose[0] + 0.3
        node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=8, heading=math.pi)
    node.dumping = True             # at the berm: this unload may run past the buzzer
    if node.drive_only:
        node.event('unload', f'drive-only: at ({node.pose[0]:.2f}, {node.pose[1]:.2f}), nose x '
                             f'{node.pose[0] - node.nose:.2f}, berm edge x {A.BERM_TARGET[1]:.2f}; pause')
        node.sleep(3.0)
        xb = node.pose[0] + 0.35
        node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=10, heading=math.pi)
        return True
    node.event('unload', f'at ({node.pose[0]:.2f}, {node.pose[1]:.2f}), drop line x '
                         f'{node.pose[0] - CM.gate_reach() - CM.GATE_DROP:.2f}')
    if node.servo:
        node.arm_to('lift', 0)      # arm back over the hopper, clear of the stream (tuck is in it)
    node.gate = L.GATE_OPEN
    node.sleep(2.0)
    x_open = node.pose[0]
    for k in range(6):
        # servo robot: yaw wiggles only. Its 5 cm cubes run out down the 35 deg floor
        # unaided, and the reverse jerk walked it 1.3 m back from the berm into a boulder
        # (2026-12-20, schematic 1: ~0.1 m east per agitation)
        node.agitate(reps=CM.AGITATE_REPS, toward=1, **({'jerk_v': 0.0} if node.servo else {}))
        if k % 2 == 1 and node.pose[0] - x_open < CM.FRONT_SPREAD - CM.UNLOAD_STEP:
            xh = node.pose[0] + CM.UNLOAD_STEP
            node.straight(-0.08, strip_y, lambda p: p[0] >= xh, timeout=5, heading=math.pi)
        node.sleep(0.8)
    node.gate = 0.0
    node.sleep(1.5)
    if node.servo:
        node.arm_to(node.TRAVEL, 0)
    # clear of the load before turning
    xb = node.pose[0] + 0.35
    node.straight(-0.15, strip_y, lambda p: p[0] >= xb, timeout=10, heading=math.pi)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cycles', type=int, default=2)
    ap.add_argument('--scoops', type=int, default=2, help='scoops per cycle')
    ap.add_argument('--time-limit', type=float, default=600.0, help='run time, s (prelims 10 min)')
    ap.add_argument('--deadline', type=float, default=None,
                    help='s; plan every cycle and scoop to END by this (margin under --time-limit '
                         'for the sim-vs-real speed and the last dump). Default --time-limit - 20: '
                         '580 in the 10 min prelims, 880 in the 15 min final')
    ap.add_argument('--scoop-margin', type=float, default=10.0,
                    help='s kept spare when a later scoop is weighed against the deadline')
    ap.add_argument('--cycle-estimate', type=float, default=220.0,
                    help='s; cycle length assumed before any cycle has been timed (then the '
                         'mean measured length + --cycle-margin decides whether another starts)')
    ap.add_argument('--cycle-margin', type=float, default=25.0,
                    help='s added to the last cycle\'s measured length before starting another')
    ap.add_argument('--unload-strips', default='0,0.30')
    ap.add_argument('--push', type=float, default=0.03)
    ap.add_argument('--real', action='store_true', help='wall clock (the real rover), not /clock')
    ap.add_argument('--drive-only', action='store_true', help='no arm or gate (see the docstring)')
    ap.add_argument('--body', default='',
                    help="the robot's outer outline 'front,rear,left,right' m from base_footprint "
                         "(rear, right negative): the body box of the turn/sweep checks and the "
                         "reverse guard. Default: the sim model's")
    ap.add_argument('--nose', type=float, default=0.24,
                    help='--drive-only: m, base_footprint to the front-most point of the chassis')
    ap.add_argument('--face-gap', type=float, default=0.30,
                    help='--drive-only: m, nose to the pile face at the dig stop')
    ap.add_argument('--berm-gap', type=float, default=0.10,
                    help='--drive-only: m, nose short of the berm target\'s near edge at the unload stop')
    ap.add_argument('--curls', type=int, default=3,
                    help='--arm servo: dig-curl-dump repeats at each dig stop, each pushing --curl-step further')
    ap.add_argument('--curl-step', type=float, default=0.05)
    ap.add_argument('--arm', default='cad', choices=['cad', 'servo'],
                    help='cad: the lift-arm bucket; servo: the 4-servo arm via bot_arm (see the docstring)')
    ap.add_argument('--pile', default='', metavar='X,Y', help='skip the pile search: face x, lane y (arena)')
    args = ap.parse_args()
    if args.deadline is None:
        args.deadline = args.time_limit - 20.0
    servo = args.arm == 'servo' and not args.drive_only
    if args.drive_only:
        q_dig = reach = None        # no arm: drive_only_dig_stop() uses the chassis nose
    elif servo:
        L.use_model('cac_bot', 'front')                 # chassis, hopper and gate are cac_bot's
        q_dig = 'dig'
        reach, s_len, s_off, s_front = servo_geometry()
    else:
        L.use_model('cac_bot', 'front')
        q_dig, reach = L.dig_geometry(L.FLOOR_DEPTH)
    offs = [float(v) for v in args.unload_strips.split(',')]

    rclpy.init()
    node = AutoLoader(sim_time=not args.real, drive_only=args.drive_only, servo=servo)
    node.nose, node.face_gap, node.berm_gap = args.nose, args.face_gap, args.berm_gap
    if servo:
        node.bucket_len, node.lane_off = s_len, s_off
        node.curls, node.curl_step = max(1, args.curls), args.curl_step
        # its pile is 5 cm cubes: 0.16 m tall at the start, ~0.10 once dug into, so the
        # 0.12 m face step (made for 10 cm cubes) loses it after one scoop (2026-12-20)
        PileFinder.STEP = 0.08
        # driving tucked: inside the chassis width, s_front ahead
        node.BODY_F = max(0.30, s_front + 0.02)
        # reverse guard: the chassis flanks, 0.05 m out (every reverse away from the pile is
        # tucked; at the pile they are off, see side_probes_on)
        node.SIDE_PROBES = [(bx, sy * (node.HALF_W + 0.05)) for bx in np.arange(node.REAR, 0.27, 0.1)
                            for sy in (1, -1)]
        node.get_logger().info(f'servo arm: collector back wall {reach:.3f} m ahead, {s_len:.3f} long, '
                               f'centre y {s_off:+.3f}; arm front tucked {s_front:.3f}')
    if args.drive_only:
        # no arm: the body box ends at the chassis nose, not the folded arm's 0.50 m
        # (turn_clear skipped look headings in the clear, 2026-12-19 random 42)
        node.BODY_F = args.nose
    if args.body:
        # the real robot, measured (rover_autonomy body:=): its sides and back, and its
        # front unless the nose sticks out further
        f, r, l, rt = (float(v) for v in args.body.split(','))
        if not (f > 0 > r and l > 0 > rt):
            sys.exit(f"--body must be 'front,rear,left,right' with rear and right negative: {args.body}")
        node.BODY_F = max(node.BODY_F, f)
        node.BODY_R = node.REAR = r
        node.BODY_HW = node.HALF_W = max(l, -rt)
        node.get_logger().info(f'body: front {node.BODY_F:.2f}, rear {r:.2f}, half width {node.HALF_W:.2f} m')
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
    node.time_limit = args.time_limit
    k = 0
    last = None             # (cycle length s, s per scoop) of the last cycle, measured
    lengths = []            # s, every finished cycle
    carry_s = None          # s, CARRY start -> unloaded, of the last cycle
    pile = None
    try:
        node.set_state('ANCHOR')
        ok = anchor(node, log)
        if ok:
            node.arm_to(node.TRAVEL, 2.0)
            node.set_state('FIND_PILE')
            if args.pile:
                fx, fy = (float(v) for v in args.pile.split(','))
                pile = {'face_x': fx, 'y': fy, 'y_span': [fy, fy], 'cells': 0, 'comp': []}
                node.event('pile', f'given: face x {fx:.2f}, lane y {fy:.2f}')
            else:
                pile = find_pile(node, log)
            ok = pile is not None
            jumps_at_find = node.jumps()
        while ok and k < args.cycles:
            left = args.deadline - (node.now() - node.t0)
            scoops = args.scoops
            if k > 0:
                # Start another cycle only if it can END inside the time limit: a fixed
                # 220 s let cycle 2 start with 266 s left and take 272 (finished at 606 s,
                # random seed 1, 2026-12-14). If a full cycle will not fit, one with fewer
                # scoops may (each scoop ~40 s).
                # The fixed --cycle-estimate only until a cycle has been timed: then the mean of
                # the measured cycles + the margin. 2026-12-22, drive-only schematic 1 with
                # cycles uncapped: cycles of 73, 144 and 97 s, then "165 s left < 198 needed"
                # idled the last 165 s. Nothing is lost if the buzzer cuts a cycle short.
                need = sum(lengths) / len(lengths) + args.cycle_margin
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

            if node.jumps() > jumps_at_find and not args.pile:
                # the pile was located in a frame that has since jumped: find it again
                node.event('pile', 'localisation jumped since the pile was found: looking again')
                node.arm_to(node.TRAVEL, 2.0)
                again = find_pile(node, log, ys=sorted(LOOK_YS, key=lambda y: abs(y - pile['y'])))
                jumps_at_find = node.jumps()
                if again is None:
                    node.event('cycle', f'cycle {k + 1}: pile not found again')
                    break
                pile = again
            n = dig(node, pile, scoops, q_dig, reach, args.push, log, fits)
            dig_s = node.now() - t_cyc
            if n == 0 and args.deadline - (node.now() - node.t0) > args.cycle_estimate:
                # the lane is dug out or the pile was misjudged: look again (from the
                # look-out nearest the old lane first) and try once more
                node.arm_to(node.TRAVEL, 2.0)
                near = sorted(LOOK_YS, key=lambda y: abs(y - pile['y']))
                again = find_pile(node, log, ys=near)
                jumps_at_find = node.jumps()
                if again is not None:
                    pile = again
                    n = dig(node, pile, args.scoops, q_dig, reach, args.push, log, fits)
            if n == 0:
                node.event('cycle', f'cycle {k + 1}: nothing dug')
                break
            node.set_state('CARRY')
            t_carry = node.now()
            strip = A.BERM_CENTRE[1] + offs[min(k, len(offs) - 1)]
            unloaded = carry_and_unload(node, strip, log)
            node.dumping = False
            if not unloaded:
                node.event('cycle', f'cycle {k + 1}: carry failed')
                break
            node.cycles_done = k + 1
            carry_s = node.now() - t_carry
            # per scoop ~ the dig phase over (scoops + the approach, about one scoop's time)
            last = (node.now() - t_cyc, dig_s / (n + 1))
            lengths.append(last[0])
            node.event('cycle', f'cycle {k + 1} done at {node.now() - node.t0:.0f} s '
                                f'(took {last[0]:.0f} s, ~{last[1]:.0f} s a scoop, carry + unload {carry_s:.0f} s)')
            k += 1
    except TimeUp:
        node.dumping = False
        node.stop()
        node.event('cycle', f'time limit {args.time_limit:.0f} s reached during cycle {k + 1}: stopped')
    node.arm_to(node.TRAVEL, 2.0)
    if node.servo:
        node.arm_to('stow', 0)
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
