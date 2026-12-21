#!/usr/bin/env python3
"""
Safety monitor: notices what the rover's own pose estimate cannot.

    python3 safety_monitor.py --ros-args -p use_sim_time:=true          # sim
    python3 safety_monitor.py --ros-args -p imu_topic:=/imu/data        # rover

It only WATCHES and REPORTS (/safety/status); it never commands motion. The
mission (autonomous_mission.py) decides what to do: stop, back out, re-send.
Hard stops stay where they were: rover_bridge.py stops on a silent /cmd_vel,
/estop or a dropped serial link, and the ESP32 has its own watchdog.

STUCK, two ways
  slip    the wheel odometry (/odom: encoders, or the bridge's dead reckoning
          of the commanded speeds) says the rover moved, the lidar says it did
          not. The scans 2 s apart are matched (2D ICP, own implementation,
          trimmed); if the wheels report >= 0.2 m but the scans agree on less
          than 35 % of it, twice in a row, the wheels are spinning in place.
          2026-12-13, slalom seed 1: stuck over the west edge with the wheels
          spinning, the wheel odometry walked the pose estimate 6 m away. The
          estimate itself cannot show this: it is BUILT from the wheels.
  stall   forward/back speed is commanded for 3 s, the wheels report < 3 cm
          (a blocked wheel, a motor or driver fault).
  Points on the ground (z < 5 cm in base_link: the tilted sim lidar sees the
  sand) and on the rover itself (< 0.45 m) are not matched: they move with it.
  motion_source:=camera (no lidar, 2026-12-21): the "scans" are ORB features of
  the colour image with a depth (the WALL-MASKED depth, depth_wall_mask.py, so
  nothing on a wall counts), put in base_link; two frames 2 s apart are matched
  by descriptor and a rigid 2D motion fitted with RANSAC. The ground's own
  texture counts here (it does not move), the rover's parts (< 0.45 m) do not.
  Fewer than CAM_MIN_INLIERS agreeing features judge nothing.
  motion_source:=auto (lidar:=assist, 2026-12-21): BOTH, the camera first. The
  lidar is a backup, used only while the camera has judged nothing for
  JUDGE_FRESH s (a bare floor, a blinded lens) and the scan is fresh. Its
  points are WALL-MASKED too (scan_wall_mask: drop points within wall_margin
  of a wall, in the arena frame; no scan at all before the tag anchor), so only
  boulders and rocks count. A missing, unplugged or stale lidar just leaves the
  camera: status "lidar" says ok / stale / absent / no_anchor, "slip_source"
  which detector judged.

TILT  roll and pitch of base_link from the IMU's ORIENTATION (imu_filter_madgwick
      on the rover, the Gazebo IMU in the sim) through TF; the accelerometer alone
      (low-passed ~0.5 s) only when the message has no orientation. warn >= 12 deg,
      stop >= 20 deg; a new level must hold 0.3 s (over 35 deg: at once); checked at
      10 Hz, published at once on a change. 2026-12-15 mission run, random 42: the
      raw accelerometer swung 2 <-> 24 deg within 0.1 s (braking, bumps, the arm)
      and made 4 false stops; the orientation does not. 2026-12-11: Nav2 reversed the rover
      up the north wall in oversize seed 1 and it flipped. 2026-12-15 live test,
      driven into a boulder at 0.2 m/s: 22 deg to 44 deg within one second, so a
      late or high threshold is useless. The real floor is hard with a thin sand
      layer: normal driving stays near level.

LOCALISATION
  map_jump      map -> odom moved >= 0.3 m or 10 deg between two 5 Hz samples:
                RTAB-Map corrected (a loop closure). 2026-12-14: false visual
                loop closures snapped the map 3-6 m in 3 of 12 runs.
  anchor_jump   arena -> map moved as much: the tag localizer re-anchored. A
                Nav2 goal already sent (in map) now points at the wrong place.
  fix age       seconds since the last tag fix (/localization/status).

    /safety/status   std_msgs/String JSON, 2 Hz and at once when tilt changes level:
      {"ok", "stuck": null|"slip"|"stall", "wheel_m", "scan_m", "match_rms",
       "tilt_deg", "roll_deg", "pitch_deg", "tilt": "ok"|"warn"|"stop",
       "map_jumps", "anchor_jumps", "last_jump": {...}, "fix_age", "events": [...]}
    map_jumps / anchor_jumps count up: a client remembers the count it saw.
"""

import json
import math
from collections import deque

import numpy as np

# ------------------------------------------------------------------ pure logic (unit-tested, no ROS)
GROUND_Z = 0.05          # m above base_link: lower scan points are the ground
SELF_R = 0.45            # m: scan points this close are the rover's own parts
MAX_RANGE = 8.0
WINDOW = 2.0             # s between the two scans compared
MIN_WHEEL = 0.20         # m of wheel travel before slip is judged
SLIP_RATIO = 0.35        # scan travel / wheel travel below this = slipping
MATCH_RMS = 0.08         # m: a worse ICP fit says nothing
MIN_POINTS = 40
HITS = 2                 # consecutive slip checks to declare / clear
JUDGE_FRESH = 3.0        # s: a detector's last judgment older than this does not count
SCAN_STALE = 1.0         # s without a scan: the lidar is 'stale'
CAM_RANGE = 4.0          # m: farther camera features are too noisy in depth
CAM_MIN_INLIERS = 15     # agreeing feature pairs for a camera motion to count
CAM_RANSAC = 0.05        # m: RANSAC inlier distance for the camera motion
STALL_S, STALL_V, STALL_M = 3.0, 0.06, 0.03
TILT_WARN, TILT_STOP, TILT_NOW = 12.0, 20.0, 35.0
TILT_HOLD = 3            # 10 Hz checks a new tilt level must hold
JUMP_M, JUMP_RAD = 0.30, math.radians(10)


def scan_points(ranges, angle_min, angle_inc, T_base_lidar):
    """Scan -> (N, 2) points in base_link, without the ground and the rover itself."""
    r = np.asarray(ranges, np.float64)
    a = angle_min + angle_inc * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.05) & (r < MAX_RANGE)
    r, a = r[ok], a[ok]
    p = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r), np.ones_like(r)])
    q = (np.asarray(T_base_lidar) @ p)[:3].T
    keep = (q[:, 2] > GROUND_Z) & (np.hypot(q[:, 0], q[:, 1]) > SELF_R)
    return q[keep, :2]


def off_walls(pts, T_arena_base, lx, ly, margin):
    """Keep the base_link points (N, 2) more than margin inside the lx x ly arena
    walls; T_arena_base: 4x4, arena <- base_link (points taken at z = 0)."""
    if len(pts) == 0:
        return pts
    R, t = np.asarray(T_arena_base)[:2, :2], np.asarray(T_arena_base)[:2, 3]
    q = pts @ R.T + t
    keep = (q[:, 0] > margin) & (q[:, 0] < lx - margin) & (q[:, 1] > margin) & (q[:, 1] < ly - margin)
    return pts[keep]


def _se2(dx, dy, dth):
    c, s = math.cos(dth), math.sin(dth)
    return np.array([[c, -s], [s, c]]), np.array([dx, dy])


def icp2d(new, old, init=(0.0, 0.0, 0.0), iters=25, trim=0.7, max_pts=250):
    """Rover motion (dx, dy, dth) in the OLD scan's frame such that R @ new + t
    lands on old; returns (dx, dy, dth, rms of the kept pairs, pairs kept)."""
    if len(new) < MIN_POINTS or len(old) < MIN_POINTS:
        return None
    rs = np.random.default_rng(0)
    if len(new) > max_pts:
        new = new[rs.choice(len(new), max_pts, replace=False)]
    if len(old) > 4 * max_pts:
        old = old[rs.choice(len(old), 4 * max_pts, replace=False)]
    dx, dy, dth = init
    k = 0
    for _ in range(iters):
        R, t = _se2(dx, dy, dth)
        p = new @ R.T + t
        d2 = ((p[:, None, :] - old[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(p)), j])
        k = max(int(trim * len(p)), MIN_POINTS // 2)
        sel = np.argsort(dist)[:k]
        a, b = new[sel], old[j[sel]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R2, _ = _se2(0, 0, th)
        t2 = cb - R2 @ ca
        step = math.hypot(t2[0] - dx, t2[1] - dy) + abs(th - dth)
        dx, dy, dth = float(t2[0]), float(t2[1]), th
        if step < 1e-4:
            break
    R, t = _se2(dx, dy, dth)
    dist = np.sqrt((((new @ R.T + t)[:, None, :] - old[None, :, :]) ** 2).sum(-1).min(1))
    sel = np.sort(dist)[:k]
    return dx, dy, dth, float(np.sqrt((sel ** 2).mean())), k


def feature_motion(new, old, init=None):
    """Like icp2d, for camera frames: new / old = ((N, 2) base_link points, (N, 32)
    ORB descriptors). Returns (dx, dy, dth, rms of the inliers, inliers) or None."""
    import cv2
    (pn, dn), (po, do) = new, old
    if len(pn) < CAM_MIN_INLIERS or len(po) < CAM_MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dn, do, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < CAM_MIN_INLIERS:
        return None
    a = np.float32([pn[g.queryIdx] for g in good])
    b = np.float32([po[g.trainIdx] for g in good])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=CAM_RANSAC,
                                         maxIters=500, confidence=0.99)
    if M is None or inl is None or int(inl.sum()) < CAM_MIN_INLIERS:
        return None
    dth = math.atan2(M[1, 0], M[0, 0])
    R, t = _se2(0.0, 0.0, dth)
    t = M[:, 2]
    k = inl.ravel().astype(bool)
    res = np.linalg.norm(a[k] @ R.T + t - b[k], axis=1)
    return float(t[0]), float(t[1]), dth, float(np.sqrt((res ** 2).mean())), int(k.sum())


def rel_pose(a, b):
    """Pose b (x, y, th) expressed in pose a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))


class SlipDetector:
    """Feed scans (t, points) and wheel poses (t, (x, y, th)); check(t) judges
    the last WINDOW seconds."""

    def __init__(self, match=None):
        self.match = match or icp2d
        self.scans = deque(maxlen=80)
        self.wheel = deque(maxlen=400)
        self.hits = self.clear = 0
        self.slipping = False
        self.last = {}
        self.judged_t = None      # scan time of the last judgment (None: never)
        self.n_frames = self.n_judged = self.n_nofit = 0
        self.last_pts = 0

    def add_scan(self, t, pts):
        self.scans.append((t, pts))
        self.n_frames += 1
        self.last_pts = len(pts[0]) if isinstance(pts, tuple) else len(pts)

    def add_wheel(self, t, pose):
        self.wheel.append((t, pose))

    def _wheel_at(self, t):
        best = min(self.wheel, key=lambda w: abs(w[0] - t), default=None)
        return best[1] if best and abs(best[0] - t) < 0.3 else None

    def check(self, t):
        if len(self.scans) < 2:
            return self.slipping
        t1, new = self.scans[-1]
        old_t, old = min(self.scans, key=lambda s: abs(s[0] - (t1 - WINDOW)))
        if t1 - old_t < 0.6 * WINDOW:
            return self.slipping
        w0, w1 = self._wheel_at(old_t), self._wheel_at(t1)
        if w0 is None or w1 is None:
            return self.slipping
        wd = rel_pose(w0, w1)
        wheel_m = math.hypot(wd[0], wd[1])
        if wheel_m < MIN_WHEEL:
            self.last = {'wheel_m': round(wheel_m, 3), 'scan_m': None, 'match_rms': None}
            self.judged_t = t1
            self.n_judged += 1
            self._vote(False)
            return self.slipping
        if self.match is icp2d:
            fits = [f for f in (icp2d(new, old, wd), icp2d(new, old, (0.0, 0.0, wd[2]))) if f]
        else:
            fits = [f for f in (self.match(new, old, wd),) if f]
        if not fits:
            self.n_nofit += 1
            return self.slipping
        f = min(fits, key=lambda f: f[3])
        scan_m = math.hypot(f[0], f[1])
        self.last = {'wheel_m': round(wheel_m, 3), 'scan_m': round(scan_m, 3), 'match_rms': round(f[3], 3)}
        if f[3] > MATCH_RMS:
            self.n_nofit += 1
            return self.slipping          # a poor fit judges nothing
        self.judged_t = t1
        self.n_judged += 1
        self._vote(scan_m < SLIP_RATIO * wheel_m)
        return self.slipping

    def _vote(self, hit):
        if hit:
            self.hits, self.clear = self.hits + 1, 0
            if self.hits >= HITS:
                self.slipping = True
        else:
            self.clear, self.hits = self.clear + 1, 0
            if self.clear >= HITS:
                self.slipping = False


class StallDetector:
    def __init__(self):
        self.cmd = deque(maxlen=400)
        self.wheel = deque(maxlen=400)

    def add_cmd(self, t, v):
        self.cmd.append((t, v))

    def add_wheel(self, t, pose):
        self.wheel.append((t, pose))

    def check(self, t):
        # Commanded motion must cover the WHOLE window, without gaps: 2026-12-15, random 42,
        # the rover stood still 7 s while the arm moved, then a back-off began and 0.5 s
        # of command over 3 s of standing still read as a stall.
        recent = [(tc, v) for tc, v in self.cmd if t - tc <= STALL_S]
        if len(recent) < 5 or recent[0][0] > t - STALL_S + 0.3:
            return False
        if any(b[0] - a[0] > 0.5 for a, b in zip(recent, recent[1:])):
            return False
        vs = [v for _, v in recent]
        if not all(abs(v) >= STALL_V for v in vs) or len({v > 0 for v in vs}) > 1:
            return False
        w = [p for tw, p in self.wheel if t - tw <= STALL_S]
        if len(w) < 2:
            return False          # no wheel data: cannot tell
        return math.hypot(w[-1][0] - w[0][0], w[-1][1] - w[0][1]) < STALL_M


def tilt_of(g):
    """(tilt, roll, pitch) deg of a gravity reading g (specific force, base_link axes)."""
    gx, gy, gz = g
    n = math.sqrt(gx * gx + gy * gy + gz * gz)
    if n < 1e-6:
        return 0.0, 0.0, 0.0
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, gz / n))))
    return tilt, math.degrees(math.atan2(gy, gz)), math.degrees(math.atan2(-gx, math.hypot(gy, gz)))


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def up_in_base(q_world_imu, R_base_imu):
    """The world's up direction in base_link axes (scaled to 9.81, so tilt_of takes
    it like a gravity reading), from the IMU's orientation and its mount."""
    R_wb = quat_matrix(*q_world_imu) @ np.asarray(R_base_imu).T
    return R_wb.T @ np.array([0.0, 0.0, 9.81])


class TiltLevel:
    """ok / warn / stop with hold: a new level counts after TILT_HOLD checks in a row."""

    def __init__(self):
        self.level, self.cand, self.n = 'ok', 'ok', 0

    def update(self, tilt):
        lvl = 'stop' if tilt >= TILT_STOP else 'warn' if tilt >= TILT_WARN else 'ok'
        if lvl == self.level:
            self.n = 0
            return self.level
        if tilt >= TILT_NOW:
            self.level, self.n = 'stop', 0
            return self.level
        self.n = self.n + 1 if lvl == self.cand else 1
        self.cand = lvl
        if self.n >= TILT_HOLD:
            self.level, self.n = lvl, 0
        return self.level


def jumped(a, b):
    """Did planar pose a -> b move by a jump (JUMP_M or JUMP_RAD)? Returns (m, rad) or None."""
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    r = abs(math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2])))
    return (d, r) if (d >= JUMP_M or r >= JUMP_RAD) else None


# ------------------------------------------------------------------ ROS node
def pick_source(detectors, t, order=('camera', 'scan')):
    """The first detector in order that judged within JUDGE_FRESH s of t, or None."""
    for n in order:
        d = detectors.get(n)
        if d is not None and d.judged_t is not None and t - d.judged_t < JUDGE_FRESH:
            return n
    return None


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener

    def yaw_of(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def matrix(tr):
        q, p = tr.rotation, tr.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        M = np.eye(4)
        M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        M[:3, 3] = [p.x, p.y, p.z]
        return M

    class SafetyMonitor(Node):
        def __init__(self):
            super().__init__('safety_monitor')
            g = lambda n, d: self.declare_parameter(n, d).value          # noqa: E731
            self.base = g('base_frame', 'base_link')
            # scan: the lidar; camera: ORB features + wall-masked depth; auto: camera, the
            # (wall-masked) lidar as a backup; none
            self.source = g('motion_source', 'scan')
            if self.source not in ('scan', 'camera', 'auto', 'none'):
                raise ValueError(f'motion_source must be scan, camera, auto or none, not {self.source!r}')
            self.det = {}
            if self.source in ('camera', 'auto'):
                self.det['camera'] = SlipDetector(feature_motion)
            if self.source in ('scan', 'auto'):
                self.det['scan'] = SlipDetector()
            self.slip_used = None
            self.slip_last = {}
            self.scan_wall_mask = bool(g('scan_wall_mask', self.source == 'auto'))
            self.wall_margin = float(g('wall_margin', 0.30))
            self.arena_frame = g('arena_frame', 'arena')
            self.scan_t = None            # wall time of the last scan (staleness)
            self.scan_state = 'off' if 'scan' not in self.det else 'absent'
            if self.scan_wall_mask:
                import os
                import sys
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import arena_layout as A
                self.lx, self.ly = A.ARENA_X, A.ARENA_Y
            self.stall = StallDetector()
            self.tf = Buffer()
            TransformListener(self.tf, self)
            self.T_lidar = None
            self.R_imu = None
            self.grav = None
            self.tilt = (0.0, 0.0, 0.0)
            self.tilt_level = 'ok'
            self.tilt_filter = TiltLevel()
            self.have_orientation = None
            self.stuck = None
            self.poses = {}                       # 'map_odom' / 'arena_map' -> last (x, y, th)
            self.jumps = {'map_jump': 0, 'anchor_jump': 0}
            self.last_jump = None
            self.fix_age = None
            self.events = deque(maxlen=30)
            if 'scan' in self.det:
                self.create_subscription(LaserScan, g('scan_topic', '/scan'), self.on_scan,
                                         qos_profile_sensor_data)
            if 'camera' in self.det:
                import cv2
                self.orb = cv2.ORB_create(nfeatures=int(g('cam_features', 600)))
                self.cam_period = 1.0 / float(g('cam_rate', 4.0))
                self.cam_last = -1e9
                self.K = None
                self.T_cam = None
                self.rgbs = deque(maxlen=10)
                self.create_subscription(CameraInfo, g('camera_info_topic', '/rgbd/camera_info'),
                                         self.on_info, 5)
                self.create_subscription(Image, g('depth_topic', '/masked/depth'), self.on_cam_depth,
                                         qos_profile_sensor_data)
                self.create_subscription(Image, g('rgb_topic', '/rgbd/image'), self.on_rgb,
                                         qos_profile_sensor_data)
            self.create_subscription(Odometry, g('wheel_odom_topic', '/odom'), self.on_odom, 20)
            self.create_subscription(Twist, g('cmd_vel_topic', '/cmd_vel'), self.on_cmd, 20)
            self.create_subscription(Imu, g('imu_topic', '/imu'), self.on_imu, qos_profile_sensor_data)
            self.create_subscription(String, '/localization/status', self.on_loc, 10)
            self.pub = self.create_publisher(String, '/safety/status', 10)
            self.create_timer(0.5, self.check)
            self.create_timer(0.1, self.check_tilt)
            self.create_timer(0.2, self.watch_tf)
            self.get_logger().info(f'watching for slip ({self.source}), stall, tilt and localisation jumps')

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def event(self, kind, text):
            self.events.append([kind, round(self.now(), 1), text])
            self.get_logger().warn(f'[{kind}] {text}')

        def on_scan(self, m):
            if self.T_lidar is None:
                try:
                    self.T_lidar = matrix(self.tf.lookup_transform(self.base, m.header.frame_id, Time()).transform)
                except TransformException:
                    return
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self.scan_t = self.now()
            pts = scan_points(m.ranges, m.angle_min, m.angle_increment, self.T_lidar)
            if self.scan_wall_mask:
                try:
                    T = matrix(self.tf.lookup_transform(self.arena_frame, self.base, Time()).transform)
                except TransformException:
                    self.scan_state = 'no_anchor'       # where the walls are is not known yet
                    return
                pts = off_walls(pts, T, self.lx, self.ly, self.wall_margin)
            self.scan_state = 'ok'
            self.det['scan'].add_scan(t, pts)

        def on_info(self, m):
            if self.K is None:
                self.K = (m.k[0], m.k[4], m.k[2], m.k[5])

        # Paired when the DEPTH arrives: the wall-masked depth always comes a few ms after
        # its colour frame (depth_wall_mask.py in between), so pairing on the colour frame
        # found only the previous depth, 1/15 s off, and dropped ~95 % of frames (2026-12-21).
        def on_rgb(self, m):
            self.rgbs.append(m)

        def on_cam_depth(self, d):
            import cv2
            td = d.header.stamp.sec + d.header.stamp.nanosec * 1e-9
            if td - self.cam_last < self.cam_period or self.K is None or not self.rgbs:
                return
            m = min(self.rgbs, key=lambda r: abs(r.header.stamp.sec + r.header.stamp.nanosec * 1e-9 - td))
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if abs(t - td) > 0.05:
                return
            if self.T_cam is None:
                try:
                    self.T_cam = matrix(self.tf.lookup_transform(self.base, d.header.frame_id, Time()).transform)
                except TransformException:
                    return
            self.cam_last = t
            if m.encoding in ('rgb8', 'bgr8'):
                img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
                gray = cv2.cvtColor(img.reshape(m.height, m.width, 3),
                                    cv2.COLOR_RGB2GRAY if m.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY)
            elif m.encoding == 'mono8':
                gray = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width]
            else:
                return
            if d.encoding == '32FC1':
                depth = np.frombuffer(d.data, np.float32).reshape(d.height, d.step // 4)[:, :d.width]
                scale = 1.0
            else:
                depth = np.frombuffer(d.data, np.uint16).reshape(d.height, d.step // 2)[:, :d.width]
                scale = 0.001
            kps, desc = self.orb.detectAndCompute(gray, None)
            if desc is None:
                self.det['camera'].add_scan(t, (np.zeros((0, 2)), np.zeros((0, 32), np.uint8)))
                return
            fx, fy, cx, cy = self.K
            sx, sy = d.width / m.width, d.height / m.height
            uv = np.array([k.pt for k in kps])
            ui = np.clip((uv[:, 0] * sx).astype(int), 0, d.width - 1)
            vi = np.clip((uv[:, 1] * sy).astype(int), 0, d.height - 1)
            z = depth[vi, ui].astype(np.float64) * scale
            ok = np.isfinite(z) & (z > 0.1) & (z < CAM_RANGE)
            P = np.stack([(uv[:, 0] - cx) / fx * z, (uv[:, 1] - cy) / fy * z, z, np.ones_like(z)])
            q = (self.T_cam @ P)[:3].T
            ok &= np.hypot(q[:, 0], q[:, 1]) > SELF_R
            self.det['camera'].add_scan(t, (q[ok, :2], desc[ok]))

        def on_odom(self, m):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            p = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))
            for d in self.det.values():
                d.add_wheel(t, p)
            self.stall.add_wheel(t, p)

        def on_cmd(self, m):
            self.stall.add_cmd(self.now(), m.linear.x)

        def on_imu(self, m):
            if self.R_imu is None:
                try:
                    self.R_imu = matrix(self.tf.lookup_transform(self.base, m.header.frame_id, Time()).transform)[:3, :3]
                except TransformException:
                    return
            q = m.orientation
            has_q = m.orientation_covariance[0] != -1.0 and abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1) < 0.05
            if has_q != self.have_orientation:
                self.have_orientation = has_q
                self.get_logger().info('tilt from the IMU orientation' if has_q else
                                       'no IMU orientation: tilt from the accelerometer (noisier)')
            if has_q:
                a = up_in_base((q.x, q.y, q.z, q.w), self.R_imu)
                self.grav = a if self.grav is None else 0.5 * self.grav + 0.5 * a
            else:
                a = self.R_imu @ np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
                self.grav = a if self.grav is None else 0.98 * self.grav + 0.02 * a   # ~0.5 s at 100 Hz

        def on_loc(self, m):
            try:
                self.fix_age = json.loads(m.data).get('last_fix_age')
            except ValueError:
                pass

        def watch_tf(self):
            for key, (parent, child) in {'map_jump': ('map', 'odom'), 'anchor_jump': ('arena', 'map')}.items():
                try:
                    tr = self.tf.lookup_transform(parent, child, Time()).transform
                except TransformException:
                    continue
                p = (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
                old = self.poses.get(key)
                self.poses[key] = p
                j = jumped(old, p) if old else None
                if j:
                    self.jumps[key] += 1
                    self.last_jump = {'kind': key, 't': round(self.now(), 1), 'm': round(j[0], 2),
                                      'deg': round(math.degrees(j[1]), 1)}
                    self.event(key, f'{parent} -> {child} jumped {j[0]:.2f} m / {math.degrees(j[1]):.0f} deg')

        def check(self):
            t = self.now()
            if 'scan' in self.det and self.scan_t is not None and t - self.scan_t > SCAN_STALE:
                self.scan_state = 'stale'
            for d in self.det.values():
                d.check(d.scans[-1][0] if d.scans else t)
            # judged_t is a sensor stamp: compare against the newest wheel stamp (same clock)
            now_s = max((d.wheel[-1][0] for d in self.det.values() if d.wheel), default=t)
            usable = {n: d for n, d in self.det.items() if n != 'scan' or self.scan_state == 'ok'}
            used = pick_source(usable, now_s)
            if used != self.slip_used:
                if self.slip_used is not None or used is not None:
                    self.get_logger().info(f'slip check now from: {used or "nothing (no judgment)"}')
                self.slip_used = used
            if used:
                self.slip_last = self.det[used].last
            stuck = 'slip' if used and self.det[used].slipping else None
            if stuck is None and self.stall.check(t):
                stuck = 'stall'
            if stuck != self.stuck:
                if stuck:
                    self.event('stuck', f'{stuck} ({self.slip_used}): {self.slip_last}')
                else:
                    self.event('stuck', 'cleared')
                self.stuck = stuck
            self.publish()

        def check_tilt(self):
            if self.grav is None:
                return
            self.tilt = tilt_of(self.grav)
            lvl = self.tilt_filter.update(self.tilt[0])
            if lvl != self.tilt_level:
                self.event('tilt', f'{lvl}: {self.tilt[0]:.0f} deg (roll {self.tilt[1]:+.0f}, '
                                   f'pitch {self.tilt[2]:+.0f})')
                self.tilt_level = lvl
                self.publish()

        def publish(self):
            s = {'ok': self.stuck is None and self.tilt_level != 'stop', 'stuck': self.stuck,
                 **{k: self.slip_last.get(k) for k in ('wheel_m', 'scan_m', 'match_rms')},
                 'motion_source': self.source, 'slip_source': self.slip_used, 'lidar': self.scan_state,
                 'tilt_deg': round(self.tilt[0], 1), 'roll_deg': round(self.tilt[1], 1),
                 'pitch_deg': round(self.tilt[2], 1), 'tilt': self.tilt_level,
                 'detectors': {n: {'frames': d.n_frames, 'points': d.last_pts, 'judged': d.n_judged,
                                   'no_fit': d.n_nofit} for n, d in self.det.items()},
                 'map_jumps': self.jumps['map_jump'], 'anchor_jumps': self.jumps['anchor_jump'],
                 'last_jump': self.last_jump, 'fix_age': self.fix_age, 'events': list(self.events)}
            self.pub.publish(String(data=json.dumps(s)))

    rclpy.init()
    n = SafetyMonitor()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
