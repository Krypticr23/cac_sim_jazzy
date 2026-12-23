#!/usr/bin/env python3
"""
Anchor the SLAM map to the ARENA frame with the start-zone ArUco markers.

    TF  arena -> map            (this node)       the arena frame: (0, 0) = SW corner
        map   -> odom           (RTAB-Map)        SLAM: loop closures, the occupancy grid
        odom  -> base_footprint (EKF)             wheels + gyro, no compass

RTAB-Map's map frame starts wherever the rover was switched on, so on its own it
knows obstacles but not where the excavation zone or the berm target is. The
rulebook allows markers only in the starting zone and on its walls (Beacon and
Marker Placement 1-7), and their positions are measured at setup, so this node
is told them (gen_competition.MARKERS: id, arena x, y, facing yaw) and nothing
else about the arena. It never reads ground truth.

Per camera frame:
  1. detect the tags (tag_family: aruco = DICT_4X4_50, apriltag = tag36h11);
  2. ONE PnP over the corners of every known tag in view, in arena coordinates
     (tags on different walls are not coplanar, which pins down yaw); a lone tag
     is solved with IPPE_SQUARE;
  3. camera pose in the arena -> base_footprint pose in the arena (TF), checked
     against the camera's known height and the rover being level;
  4. with map -> base_footprint at the image stamp: arena -> map candidate.
Frames taken while turning faster than max_turn_rate are skipped (motion blur
and TF timing turn a turn into a yaw error).

More cameras: extra_cameras:='/rear_cam/image|/rear_cam/camera_info' (comma-separated
image|camera_info pairs). Each is solved on its own, with its own intrinsics and
mount (TF), and its fixes go into the same filter. The rear webcam sees the
start-zone tags while the RealSense looks away from them, on every outbound leg.
An uncalibrated webcam publishes a camera_info with K = 0: uncalibrated_hfov_deg
(> 0) then stands in for it (a pinhole of that width, no distortion; ranges off
by the HFOV's error, so calibrate it).

Filtering: the first fix is the median of min_initial candidates (multi-tag ones
if there are enough). After it, a candidate is blended in (gain_multi for 2+
tags, gain_single for one tag, the latter only within single_max_range) if it is
within gate_xy / gate_yaw of the current anchor; outlier_reinit outliers in a row
re-anchor (the map really did jump) -- only 2+ tag outliers that agree with each
other count; single-tag outliers are dropped.

    /localization/status   std_msgs/String JSON: initialized, fixes, last fix age,
                           tags in the last fix, last correction
    /localization/marker_pose  geometry_msgs/PoseStamped, base_footprint in arena,
                           per accepted candidate (for logging / evaluation)
"""

import json
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_competition as G      # noqa: E402  (MARKERS, MARKER_SIDE, MARKER_TOP)
import gen_markers as GM         # noqa: E402  (BORDER_FRACTION)

_NEW_API = hasattr(cv2.aruco, 'ArucoDetector')


def yaw_of_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def mat_of_tf_q(q):
    """3x3 from a geometry_msgs Quaternion."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_of_tf(t):
    """4x4 from a geometry_msgs Transform."""
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


def quat_of_mat(R):
    """(x, y, z, w) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


def pose2(x, y, yaw):
    return np.array([x, y, yaw], dtype=float)


def compose2(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return pose2(a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse2(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return pose2(-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


def tag_corners_arena(x, y, yaw, black, centre_z, face_off=0.011):
    """3D arena coordinates of a tag's four black-square corners, in OpenCV's
    order (top-left, top-right, bottom-right, bottom-left as seen from the front).
    The plate's +X face carries the tag; its outward normal is the plate yaw,
    'up' is +Z, and 'right' (seen from the front) is normal x up."""
    n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(n, up) * -1.0      # seen from the front, i.e. looking along -n
    c = np.array([x, y, centre_z]) + n * face_off
    h = black / 2
    return np.array([c - right * h + up * h, c + right * h + up * h,
                     c + right * h - up * h, c - right * h - up * h])


class MarkerLocalizer(Node):
    def __init__(self):
        super().__init__('marker_localizer')
        p = self.declare_parameter
        p('image_topic', '/rgbd/image')
        p('camera_info_topic', '/rgbd/camera_info')
        p('imu_topic', '/imu')
        p('arena_frame', 'arena')
        p('map_frame', 'map')
        p('base_frame', 'base_footprint')
        p('max_turn_rate', 0.25)          # rad/s; frames taken faster are skipped
        p('max_range', 4.5)               # m, camera to the nearest tag used
        p('single_max_range', 2.0)        # m, a lone tag is trusted only this close
        p('min_initial', 5)
        p('gain_multi', 0.3)
        p('gain_single', 0.1)
        p('gate_xy', 0.5)
        p('gate_yaw', math.radians(15))
        p('outlier_reinit', 8)
        p('height_tol', 0.12)             # m, solved camera height vs the URDF's
        p('tilt_tol', math.radians(8))    # solved camera roll/pitch vs the URDF's
        p('grade_z', 0.0)                 # arena z of the sand surface in this frame
        # Frames looked at, at most (Hz, wall clock). The camera gives 15; ArUco on
        # every one of them was a third of a core, and the filter needs only a few
        # fixes a second (min_initial 5 for the first, then a slow blend). 0 = all.
        p('max_rate', 5.0)
        p('tag_family', G.TAG_FAMILY)     # aruco (DICT_4X4_50) or apriltag (tag36h11)
        p('extra_cameras', '')            # 'image|camera_info,...' (e.g. the rear webcam)
        p('uncalibrated_hfov_deg', 0.0)   # K for a camera_info with K = 0; 0 = wait for a real one
        g = lambda n: self.get_parameter(n).value     # noqa: E731
        self.arena, self.map, self.base = g('arena_frame'), g('map_frame'), g('base_frame')

        black = G.MARKER_SIDE / (1 + 2 * GM.BORDER_FRACTION)
        centre_z = g('grade_z') + G.MARKER_TOP - G.MARKER_SIDE / 2
        self.black = black
        self.tags = {mid: tag_corners_arena(x, y, yaw, black, centre_z) for mid, x, y, yaw in G.MARKERS}
        fam = g('tag_family')
        if fam not in GM.FAMILIES:
            raise ValueError(f'tag_family must be one of {sorted(GM.FAMILIES)}, not {fam!r}')
        d = cv2.aruco.getPredefinedDictionary(GM.FAMILIES[fam])
        if _NEW_API:
            self._det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
            self.detect = lambda img: self._det.detectMarkers(img)
        else:
            prm = cv2.aruco.DetectorParameters_create()
            self.detect = lambda img: cv2.aruco.detectMarkers(img, d, parameters=prm)

        self.bridge = CvBridge()
        self.R_base_imu = None
        self.turn_rate = 0.0
        self.imu_up = None
        self.imu_tilt = None              # rad, the base from level (IMU)
        self.anchor = None                # arena -> map, (x, y, yaw)
        self.cands = []
        self.fixes = 0
        self.outliers = 0
        self.out_run = []
        self.last_fix_t = None
        self.last = {}

        self.tf_buf = Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = TransformListener(self.tf_buf, None, spin_thread=True)
        self.tf_pub = TransformBroadcaster(self)
        self.status_pub = self.create_publisher(String, '/localization/status', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/localization/marker_pose', 10)
        # every tag the camera has seen, where it SAW it: on the map (RViz), latched.
        # A plate drawn away from the tag's real spot is the localisation error.
        self.seen = {}                  # id -> (T_map_tag, detections)
        self.tag_pub = self.create_publisher(
            MarkerArray, '/localization/tag_markers',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        pairs = [(g('image_topic'), g('camera_info_topic'))]
        for item in g('extra_cameras').split(','):
            if item.strip():
                img, _, info = item.strip().partition('|')
                if not info:
                    raise ValueError(f'extra_cameras: {item!r} is not image|camera_info')
                pairs.append((img.strip(), info.strip()))
        self.cams = []
        for img, info in pairs:
            cam = {'name': img, 'K': None, 'D': None, 'frame': None, 'T_base_cam': None,
                   'last_frame_t': 0.0, 'fixes': 0, 'detections': 0}
            self.cams.append(cam)
            self.create_subscription(CameraInfo, info, lambda m, c=cam: self.on_info(m, c), 10)
            self.create_subscription(Image, img, lambda m, c=cam: self.on_image(m, c),
                                     qos_profile_sensor_data)
        self.create_subscription(Imu, g('imu_topic'), self.on_imu, qos_profile_sensor_data)
        self.create_timer(0.05, self.publish_tf)
        self.create_timer(1.0, self.publish_status)
        self.get_logger().info(f'{len(self.tags)} start-zone tags, black side {black:.4f} m, '
                               f'cameras {[c["name"] for c in self.cams]}; '
                               f'waiting for a fix to publish {self.arena} -> {self.map}')

    # ------------------------------------------------------------------ io
    def on_info(self, m, cam):
        if cam['K'] is not None:
            return
        if m.k[0] > 0:
            cam['K'] = np.array(m.k, dtype=float).reshape(3, 3)
            cam['D'] = np.array(m.d, dtype=float) if len(m.d) else np.zeros(5)
        else:
            hfov = self.get_parameter('uncalibrated_hfov_deg').value
            if hfov <= 0 or not m.width:
                return
            f = m.width / 2 / math.tan(math.radians(hfov) / 2)
            cam['K'] = np.array([[f, 0, m.width / 2], [0, f, m.height / 2], [0, 0, 1]], dtype=float)
            cam['D'] = np.zeros(5)
            self.get_logger().warn(f'{cam["name"]}: camera_info has no calibration; using a '
                                   f'{hfov:.0f} deg pinhole (f {f:.0f} px). Calibrate it.')
        cam['frame'] = m.header.frame_id

    def on_imu(self, m):
        """Yaw rate about the BASE's z axis. The sim's imu_link is level with the
        base, but the RealSense D435i reports in camera_imu_optical_frame (z
        forward, y down): its angular_velocity.z is roll, and a turn shows on y."""
        w = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        if self.R_base_imu is None and m.header.frame_id:
            try:
                self.R_base_imu = mat_of_tf(self.lookup(self.base, m.header.frame_id, Time()).transform)[:3, :3]
                self.get_logger().info(f'IMU frame {m.header.frame_id}: yaw rate taken about {self.base} z')
            except TransformException:
                pass
        if self.R_base_imu is not None:
            w = self.R_base_imu @ w
            # the base's tilt from level, for the geometry check: from the IMU's
            # orientation when it has one (the sim, imu_filter_madgwick on the rover),
            # else from the accelerometer, low-passed
            q = m.orientation
            if m.orientation_covariance[0] != -1.0 and abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1) < 0.05:
                up = (mat_of_tf_q(q) @ self.R_base_imu.T).T @ np.array([0.0, 0.0, 1.0])
            else:
                a = self.R_base_imu @ np.array([m.linear_acceleration.x, m.linear_acceleration.y,
                                                m.linear_acceleration.z])
                up = a / max(np.linalg.norm(a), 1e-6)
                if self.imu_up is not None:
                    up = 0.98 * self.imu_up + 0.02 * up
            self.imu_up = up
            self.imu_tilt = math.acos(max(-1.0, min(1.0, float(up[2] / max(np.linalg.norm(up), 1e-6)))))
        self.turn_rate = abs(float(w[2]))

    def lookup(self, target, source, stamp):
        return self.tf_buf.lookup_transform(target, source, stamp, timeout=Duration(seconds=0.05))

    # ------------------------------------------------------------------ fix
    def on_image(self, msg, cam):
        if cam['K'] is None or self.turn_rate > self.get_parameter('max_turn_rate').value:
            return
        rate = self.get_parameter('max_rate').value
        t = time.monotonic()
        if rate > 0 and t - cam['last_frame_t'] < 1.0 / rate:
            return
        cam['last_frame_t'] = t
        img = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        corners, ids, _ = self.detect(img)
        if ids is None:
            return
        frame = msg.header.frame_id or cam['frame']
        stamp = Time.from_msg(msg.header.stamp)
        try:
            if cam['T_base_cam'] is None:
                cam['T_base_cam'] = mat_of_tf(self.lookup(self.base, frame, Time()).transform)
            tf_mb = self.lookup(self.map, self.base, stamp).transform
        except TransformException:
            return
        cam['detections'] += 1
        self.K, self.D, self.T_base_cam = cam['K'], cam['D'], cam['T_base_cam']
        self.mark_tags(corners, ids, mat_of_tf(tf_mb), msg.header.stamp)
        obj, imgp, used = [], [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in self.tags:
                obj.append(self.tags[int(i)])
                imgp.append(c.reshape(4, 2))
                used.append(int(i))
        if not used:
            return
        obj = np.concatenate(obj).astype(np.float64)
        imgp = np.concatenate(imgp).astype(np.float64)
        if len(used) == 1:
            h = self.black / 2
            local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(local, imgp, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                return
            # tag-local -> arena: the same corners, so fit the rigid transform
            R_tc, _ = cv2.Rodrigues(rvec)
            cam_pts = (R_tc @ local.T + tvec).T             # corners in the camera
            T_cam_arena = self.rigid(obj, cam_pts)
        else:
            ok, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.D, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return
            ok, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.D, rvec, tvec, True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            R_ca, _ = cv2.Rodrigues(rvec)
            T_cam_arena = np.eye(4)
            T_cam_arena[:3, :3] = R_ca
            T_cam_arena[:3, 3] = tvec.flatten()
        T_arena_cam = np.linalg.inv(T_cam_arena)
        rng = min(np.linalg.norm(T_cam_arena[:3, :3] @ self.tags[i].mean(axis=0) + T_cam_arena[:3, 3])
                  for i in used)
        g = lambda n: self.get_parameter(n).value     # noqa: E731
        if rng > g('max_range') or (len(used) == 1 and rng > g('single_max_range')):
            self.last = {'rejected': 'range', 'range': round(float(rng), 2), 'tags': used}
            return
        # the camera's height and tilt must be what the URDF says
        T_arena_base = T_arena_cam @ np.linalg.inv(self.T_base_cam)
        z_err = T_arena_base[2, 3] - g('grade_z')
        zb = T_arena_base[:3, 2]                            # base z axis in the arena
        tilt = math.acos(max(-1.0, min(1.0, zb[2])))
        # against the IMU's tilt, not against level: 2026-12-21 the drive-only sim rover
        # squats ~10 deg nose-up once it turns in place, and every tag view was refused
        if abs(z_err) > g('height_tol') or abs(tilt - (self.imu_tilt or 0.0)) > g('tilt_tol'):
            self.last = {'rejected': 'geometry', 'z_err': round(float(z_err), 3),
                         'tilt_deg': round(math.degrees(tilt), 1),
                         'imu_tilt_deg': None if self.imu_tilt is None else round(math.degrees(self.imu_tilt), 1),
                         'tags': used}
            return
        base_arena = pose2(T_arena_base[0, 3], T_arena_base[1, 3],
                           math.atan2(T_arena_base[1, 0], T_arena_base[0, 0]))
        base_map = pose2(tf_mb.translation.x, tf_mb.translation.y, yaw_of_q(tf_mb.rotation))
        cand = compose2(base_arena, inverse2(base_map))     # arena -> map
        before = self.fixes
        self.accept(cand, len(used), rng, base_arena, msg.header.stamp)
        cam['fixes'] += self.fixes - before
        self.last['camera'] = cam['name']

    def mark_tags(self, corners, ids, T_map_base, stamp):
        """Each tag in this frame, solved on its own (IPPE square) and put on the map
        through the rover's map pose: /localization/tag_markers, one plate + label per
        tag id, averaged over its detections. Drawn whether or not the fix is accepted."""
        h = self.black / 2
        local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        for c, i in zip(corners, ids.flatten()):
            ok, rvec, tvec = cv2.solvePnP(local, c.reshape(4, 2).astype(np.float64), self.K, self.D,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or np.linalg.norm(tvec) > self.get_parameter('max_range').value:
                continue
            T_cam_tag = np.eye(4)
            T_cam_tag[:3, :3] = cv2.Rodrigues(rvec)[0]
            T_cam_tag[:3, 3] = tvec.flatten()
            T = T_map_base @ self.T_base_cam @ T_cam_tag
            prev, n = self.seen.get(int(i), (None, 0))
            if prev is not None:            # running mean of the position; latest orientation
                T[:3, 3] = (prev[:3, 3] * n + T[:3, 3]) / (n + 1)
            first = prev is None
            self.seen[int(i)] = (T, min(n + 1, 50))
            if first:
                x, y = T[0, 3], T[1, 3]
                self.get_logger().info(f'tag {int(i)} seen: map ({x:.2f}, {y:.2f}), '
                                       f'{np.linalg.norm(tvec):.2f} m from the camera')
        arr = MarkerArray()
        for k, (tid, (T, n)) in enumerate(sorted(self.seen.items())):
            q = quat_of_mat(T[:3, :3])
            known = tid in self.tags
            plate = Marker()
            plate.header.frame_id, plate.header.stamp = self.map, stamp
            plate.ns, plate.id, plate.type = 'tag', tid, Marker.CUBE
            plate.pose.position.x, plate.pose.position.y, plate.pose.position.z = (float(v) for v in T[:3, 3])
            (plate.pose.orientation.x, plate.pose.orientation.y,
             plate.pose.orientation.z, plate.pose.orientation.w) = q
            plate.scale.x = plate.scale.y = G.MARKER_SIDE
            plate.scale.z = 0.02
            plate.color.r, plate.color.g, plate.color.b, plate.color.a = \
                ((0.1, 0.9, 0.2, 0.9) if known else (1.0, 0.5, 0.0, 0.9))
            label = Marker()
            label.header = plate.header
            label.ns, label.id, label.type = 'tag_label', tid, Marker.TEXT_VIEW_FACING
            label.pose.position.x, label.pose.position.y = plate.pose.position.x, plate.pose.position.y
            label.pose.position.z = plate.pose.position.z + 0.3
            label.pose.orientation.w = 1.0
            label.scale.z = 0.18
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = f'tag {tid}' + ('' if known else ' (not a start tag)') + f'  x{n}'
            arr.markers += [plate, label]
        self.tag_pub.publish(arr)

    @staticmethod
    def rigid(src, dst):
        """4x4 T with T @ src = dst (Kabsch), points as rows."""
        cs, cd = src.mean(axis=0), dst.mean(axis=0)
        H = (src - cs).T @ (dst - cd)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1, 1, d]) @ U.T
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = cd - R @ cs
        return T

    def accept(self, cand, ntags, rng, base_arena, stamp):
        g = lambda n: self.get_parameter(n).value     # noqa: E731
        self.last = {'tags': ntags, 'range': round(float(rng), 2),
                     'base_arena': [round(float(v), 3) for v in base_arena]}
        if self.anchor is None:
            self.cands.append((ntags, cand))
            multi = [c for n, c in self.cands if n >= 2]
            pool = multi if len(multi) >= g('min_initial') else (
                [c for _, c in self.cands] if len(self.cands) >= 3 * g('min_initial') else None)
            if pool is None:
                return
            arr = np.array(pool)
            yaw = math.atan2(np.median(np.sin(arr[:, 2])), np.median(np.cos(arr[:, 2])))
            self.anchor = pose2(np.median(arr[:, 0]), np.median(arr[:, 1]), yaw)
            self.get_logger().info(f'anchored: arena -> map ({self.anchor[0]:.3f}, {self.anchor[1]:.3f}, '
                                   f'{math.degrees(self.anchor[2]):.1f} deg) from {len(pool)} candidates')
            self.fixes += 1
            self.last_fix_t = self.now_s()
            self.cands = []
            return
        dxy = math.hypot(cand[0] - self.anchor[0], cand[1] - self.anchor[1])
        dyaw = abs(wrap(cand[2] - self.anchor[2]))
        if dxy > g('gate_xy') or dyaw > g('gate_yaw'):
            self.last['outlier'] = [round(dxy, 3), round(math.degrees(dyaw), 1)]
            # Only multi-tag outliers that agree WITH EACH OTHER may move the anchor: a
            # single tag is ambiguous (a plate seen from behind, the IPPE flip), and a
            # run of unrelated outliers is noise, not a map jump (2026-12-10: eight
            # single-tag fixes of one marker seen from behind re-anchored 180 deg off).
            if ntags < 2:
                return
            ref = self.out_run[0] if self.out_run else None
            if ref is None or math.hypot(cand[0] - ref[0], cand[1] - ref[1]) > g('gate_xy') or \
                    abs(wrap(cand[2] - ref[2])) > g('gate_yaw'):
                self.out_run = []
            self.out_run.append(cand)
            self.outliers = len(self.out_run)
            if self.outliers >= g('outlier_reinit'):
                arr = np.array(self.out_run)
                yaw = math.atan2(np.median(np.sin(arr[:, 2])), np.median(np.cos(arr[:, 2])))
                self.anchor = pose2(np.median(arr[:, 0]), np.median(arr[:, 1]), yaw)
                self.get_logger().warn(f'{self.outliers} consistent multi-tag outliers: re-anchored to '
                                       f'({self.anchor[0]:.3f}, {self.anchor[1]:.3f}, '
                                       f'{math.degrees(self.anchor[2]):.1f} deg)')
                self.out_run, self.outliers = [], 0
                self.fixes += 1
                self.last_fix_t = self.now_s()
            return
        self.out_run, self.outliers = [], 0
        k = g('gain_multi') if ntags >= 2 else g('gain_single')
        self.anchor = pose2(self.anchor[0] + k * (cand[0] - self.anchor[0]),
                            self.anchor[1] + k * (cand[1] - self.anchor[1]),
                            wrap(self.anchor[2] + k * wrap(cand[2] - self.anchor[2])))
        self.fixes += 1
        self.last_fix_t = self.now_s()
        self.last['correction'] = [round(dxy * k, 3), round(math.degrees(dyaw) * k, 2)]
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = self.arena, stamp
        ps.pose.position.x, ps.pose.position.y = float(base_arena[0]), float(base_arena[1])
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(base_arena[2] / 2), math.cos(base_arena[2] / 2)
        self.pose_pub.publish(ps)

    # ------------------------------------------------------------------ out
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_tf(self):
        if self.anchor is None:
            return
        t = TransformStamped()
        # stamped a little ahead, as AMCL does, so lookups at sensor stamps never extrapolate
        t.header.stamp = (self.get_clock().now() + Duration(seconds=0.2)).to_msg()
        t.header.frame_id, t.child_frame_id = self.arena, self.map
        t.transform.translation.x, t.transform.translation.y = float(self.anchor[0]), float(self.anchor[1])
        t.transform.rotation.z = math.sin(self.anchor[2] / 2)
        t.transform.rotation.w = math.cos(self.anchor[2] / 2)
        self.tf_pub.sendTransform(t)

    def publish_status(self):
        s = {'initialized': self.anchor is not None, 'fixes': self.fixes,
             'pending_candidates': len(self.cands),
             'last_fix_age': None if self.last_fix_t is None else round(self.now_s() - self.last_fix_t, 1),
             'anchor': None if self.anchor is None else [round(float(v), 4) for v in self.anchor],
             'last': self.last,
             # per camera: frames with a tag in them, fixes taken into the filter
             'cameras': {c['name']: {'tag_frames': c['detections'], 'fixes': c['fixes'],
                                     'calibrated': c['K'] is not None} for c in self.cams}}
        self.status_pub.publish(String(data=json.dumps(s)))


def main():
    rclpy.init()
    n = MarkerLocalizer()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as e:          # Ctrl-C mid-spin: 'the given context is not valid'
        if 'context' not in str(e):
            raise


if __name__ == '__main__':
    main()
