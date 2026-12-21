#!/usr/bin/env python3
"""
Field calibration of the real rover. Each mode prints the launch argument to change.

    # rover_real.launch.py or rover_autonomy.launch.py running, mission OFF, space around the rover
    python3 scripts/calibrate.py direction --yes      # wiring and lidar mount (moves ~0.3 m and back)
    python3 scripts/calibrate.py drive --dist 3 --yes # max_wheel_speed (drives 3 m forward)
    python3 scripts/calibrate.py spin --yes           # track_scale (turns 360 deg in place)
    python3 scripts/calibrate.py mounts               # camera height / pitch from the tags (no motion)

Run them in that order: direction fixes signs, drive fixes speed, spin fixes the
turn. Anything that moves needs --yes; Ctrl-C stops the wheels. Speeds are
capped at 0.2 m/s and 0.6 rad/s, and a tilt 'stop' from safety_monitor.py ends
the move.

direction  Drives 0.3 m forward. The CAMERA is the referee (it is mounted facing
           forward): the depth straight ahead must shrink. Face something 1-3 m
           away (a box, a wall, a person). Then:
             camera closer, /odom_icp +x   wiring and lidar both right
             camera closer, /odom_icp -x   lidar mounted backwards: lidar_yaw_deg:=180
             camera farther                the wheels run backwards: invert_left:=true invert_right:=true
                                           (keep swap_sides) and run direction again
           Then a left turn (angular.z > 0): the gyro must read counter-clockwise,
           else the sides are swapped: toggle swap_sides. It drives back afterwards.
drive      Commands --dist at --speed; the bridge's /odom is what was COMMANDED
           (no encoders: dead reckoning). The travelled distance is /odom_icp, or a
           tape measure with --tape (you type it in, the best truth there is).
           new max_wheel_speed = old x travelled / commanded.
           With the v2 drive board's encoders live (/rover/status "ENC live"), /odom
           is what the WHEELS turned instead, so it gives two numbers:
           new ticks_per_rev = old x encoder distance / travelled, and
           new max_wheel_speed = old x true steady speed / --speed (the middle half of
           the run, so the start ramp does not count).
spin       Turns until the gyro has --turns x 360 deg; compares the yaw the bridge
           commanded. Skid steer on sand over a hard floor skates: the effective
           track is wider than the wheel track. new track_scale = old x commanded / gyro.
mounts     Solves the camera pose from the start-zone tags (gen_competition.MARKERS,
           measured at setup) and compares its height and pitch with the URDF's
           (TF base_footprint -> camera). The localizer rejects every fix if the
           height is 0.12 m off, so this is the first thing to check if it never anchors.
"""

import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CAM = '/camera/camera'
V_MAX, W_MAX = 0.2, 0.6


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rel(a, b):
    """Pose b (x, y, th) in pose a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])


def mat(tr):
    q, p = tr.rotation, tr.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['direction', 'drive', 'spin', 'mounts'])
    ap.add_argument('--yes', action='store_true', help='allow the rover to move')
    ap.add_argument('--dist', type=float, default=3.0, help='drive: metres commanded')
    ap.add_argument('--speed', type=float, default=0.15, help='drive: m/s')
    ap.add_argument('--turns', type=float, default=1.0, help='spin: turns')
    ap.add_argument('--rate', type=float, default=0.4, help='spin: rad/s commanded')
    ap.add_argument('--tape', action='store_true', help='drive: type in the taped distance')
    ap.add_argument('--sim', action='store_true', help='sim topics and sim time')
    ap.add_argument('--tag-family', default=None, help='mounts: aruco or apriltag (default gen_competition)')
    a = ap.parse_args()
    if a.mode != 'mounts' and not a.yes:
        sys.exit(f'{a.mode} moves the rover: clear the space around it and add --yes')

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rcl_interfaces.srv import GetParameters
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, Imu
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener

    img_t = '/rgbd/image' if a.sim else CAM + '/color/image_raw'
    dep_t = '/rgbd/depth_image' if a.sim else CAM + '/aligned_depth_to_color/image_raw'
    info_t = '/rgbd/camera_info' if a.sim else CAM + '/color/camera_info'
    imu_t = '/imu' if a.sim else '/imu/data'

    class Cal(Node):
        def __init__(self):
            super().__init__('calibrate', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=a.sim)])
            self.tf = Buffer()
            TransformListener(self.tf, self)
            self.lock = threading.Lock()
            self.odom = self.icp = None
            self.gyro_z = 0.0
            self.R_imu = None
            self.depth = self.image = self.K = None
            self.safety = {}
            self.create_subscription(Odometry, '/odom', lambda m: self._pose('odom', m), 20)
            self.create_subscription(Odometry, '/odom_icp', lambda m: self._pose('icp', m), 20)
            self.create_subscription(Imu, imu_t, self.on_imu, qos_profile_sensor_data)
            self.create_subscription(Image, dep_t, lambda m: setattr(self, 'depth', m), qos_profile_sensor_data)
            self.create_subscription(Image, img_t, lambda m: setattr(self, 'image', m), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, info_t, self.on_info, 10)
            self.create_subscription(String, '/safety/status', lambda m: setattr(self, 'safety', json.loads(m.data)), 10)
            self.rover_status = ''
            self.create_subscription(String, '/rover/status', lambda m: setattr(self, 'rover_status', m.data), 10)
            self.odom_hist = []        # (t, x, y) of /odom, for drive's steady speed
            self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
            self.yaw_gyro = 0.0
            self.t_imu = None

        def _pose(self, key, m):
            p = m.pose.pose
            setattr(self, key, (p.position.x, p.position.y, yaw_of(p.orientation)))
            if key == 'odom':
                self.odom_hist = self.odom_hist[-2000:] + [(self.now(), p.position.x, p.position.y)]

        def on_info(self, m):
            if m.k[0] > 0:
                self.K, self.D = np.array(m.k).reshape(3, 3), np.array(m.d)

        def on_imu(self, m):
            if self.R_imu is None:
                try:
                    self.R_imu = mat(self.tf.lookup_transform('base_link', m.header.frame_id, Time()).transform)[:3, :3]
                except TransformException:
                    return
            w = self.R_imu @ np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            with self.lock:
                if self.t_imu is not None and 0 < t - self.t_imu < 0.2:
                    self.yaw_gyro += w[2] * (t - self.t_imu)
                self.t_imu = t
                self.gyro_z = w[2]

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def wait(self, secs):
            t0 = self.now()
            while self.now() - t0 < secs:
                time.sleep(0.02)

        def drive(self, v, w, until, timeout):
            """Publish (v, w) at 20 Hz until until() or timeout; always stops.
            self.interrupted says whether a tilt stop ended it (then no result is valid)."""
            v, w = max(-V_MAX, min(V_MAX, v)), max(-W_MAX, min(W_MAX, w))
            t0 = self.now()
            self.interrupted = False
            try:
                while self.now() - t0 < timeout and not until():
                    if self.safety.get('tilt') == 'stop':
                        print('  tilt stop from safety_monitor: move ended')
                        self.interrupted = True
                        break
                    m = Twist()
                    m.linear.x, m.angular.z = v, w
                    self.cmd.publish(m)
                    time.sleep(0.05)
            finally:
                for _ in range(5):
                    self.cmd.publish(Twist())
                    time.sleep(0.05)
            return self.now() - t0

        def depth_ahead(self):
            """Median depth (m) of the centre 20 % of the aligned depth image."""
            m = self.depth
            if m is None:
                return None
            d = np.frombuffer(bytes(m.data), np.float32 if m.encoding == '32FC1' else np.uint16)
            d = d.reshape(m.height, m.width).astype(float) * (1.0 if m.encoding == '32FC1' else 0.001)
            h, w = d.shape
            c = d[int(0.4 * h):int(0.6 * h), int(0.4 * w):int(0.6 * w)]
            c = c[np.isfinite(c) & (c > 0.2) & (c < 6.0)]
            return float(np.median(c)) if c.size > 50 else None

        def bridge_param(self, name):
            cli = self.create_client(GetParameters, '/rover_bridge/get_parameters')
            if not cli.wait_for_service(timeout_sec=2.0):
                return None
            f = cli.call_async(GetParameters.Request(names=[name]))
            t0 = time.time()
            while not f.done() and time.time() - t0 < 3:
                time.sleep(0.02)
            if not f.done() or not f.result().values:
                return None
            v = f.result().values[0]
            return {1: v.bool_value, 2: v.integer_value, 3: v.double_value}.get(v.type)

    rclpy.init()
    n = Cal()
    # Single-threaded: rclpy's MultiThreadedExecutor spun a whole core here and starved
    # the main thread's /cmd_vel loop for up to 2.7 s (measured 2026-12-21), past the
    # bridge's 0.5 s cmd_timeout, so the rover drove in jerks during 'drive'.
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        time.sleep(2.0)
        {'direction': direction, 'drive': drive, 'spin': spin, 'mounts': mounts}[a.mode](n, a)
    except KeyboardInterrupt:
        print('\ninterrupted')
    finally:
        for _ in range(5):
            n.cmd.publish(Twist())
            time.sleep(0.05)
        rclpy.shutdown()


def need(n, *keys):
    t0 = time.time()
    while time.time() - t0 < 5 and any(getattr(n, k) is None for k in keys):
        time.sleep(0.1)
    missing = [k for k in keys if getattr(n, k) is None]
    if missing:
        sys.exit(f'no data for: {", ".join(missing)} (is the stack up? see preflight.py)')


def direction(n, a):
    need(n, 'odom', 'depth')
    d0, i0, o0 = n.depth_ahead(), n.icp, n.odom
    if d0 is None:
        sys.exit('nothing in front of the camera within 6 m: face a box or a wall 1-3 m away')
    print(f'depth ahead {d0:.2f} m; driving 0.3 m forward')
    n.drive(0.12, 0.0, lambda: math.hypot(*rel(o0, n.odom)[:2]) >= 0.3, timeout=6)
    n.wait(1.0)
    d1, i1 = n.depth_ahead(), n.icp
    cam = None if d1 is None else d1 - d0
    icp = rel(i0, i1)[0] if (i0 and i1) else None
    print(f'  camera depth ahead: {d0:.2f} -> {d1 if d1 is None else round(d1, 2)} m  '
          f'(change {"?" if cam is None else f"{cam:+.2f}"})')
    print(f'  /odom_icp forward:  {"no /odom_icp" if icp is None else f"{icp:+.2f} m"}')
    with n.lock:
        n.yaw_gyro = 0.0
    print('left turn, 0.4 rad/s for 2 s')
    o1 = n.odom
    n.drive(0.0, 0.4, lambda: False, timeout=2.0)
    n.wait(0.8)
    gyro = n.yaw_gyro
    print(f'  gyro yaw: {math.degrees(gyro):+.0f} deg   /odom (commanded) yaw: '
          f'{math.degrees(rel(o1, n.odom)[2]):+.0f} deg')
    print('driving back')
    n.drive(0.0, -0.4, lambda: False, timeout=2.0)
    o2 = n.odom
    n.drive(-0.12, 0.0, lambda: math.hypot(*rel(o2, n.odom)[:2]) >= 0.3, timeout=6)

    print('\nVERDICT')
    if cam is None or abs(cam) < 0.05:
        print('  camera saw no clear change: did the rover move? face something 1-3 m away and run again')
    elif cam < 0:
        print('  wheels: forward is forward')
        if icp is None:
            print('  lidar: no /odom_icp to check (odom_source:=icp)')
        elif icp > 0.1:
            print('  lidar: mounted as the URDF says')
        elif icp < -0.1:
            print('  lidar: mounted BACKWARDS -> launch with lidar_yaw_deg:=180')
        else:
            print(f'  lidar: ICP saw {icp:+.2f} m for ~0.3 m driven: ICP is not tracking (featureless view?)')
    else:
        print('  wheels: the rover went BACKWARDS -> invert_left:=true invert_right:=true (keep swap_sides),')
        print('          then run direction again')
    if abs(gyro) < math.radians(10):
        print('  turn: the gyro saw no turn (IMU frame in TF? wheels slipping?)')
    elif gyro > 0:
        print('  turn: left is left')
    else:
        print('  turn: a LEFT command turned RIGHT -> toggle swap_sides')


def drive(n, a):
    need(n, 'odom')
    o0, i0 = n.odom, n.icp
    enc = 'ENC live' in n.rover_status
    t_start = n.now()
    print('/odom from the ENCODERS (v2 board): calibrating ticks_per_rev and max_wheel_speed' if enc else
          '/odom dead-reckoned from the commands (no encoders): calibrating max_wheel_speed')
    print(f'driving {a.dist:.2f} m at {a.speed:.2f} m/s (commanded)')
    n.drive(a.speed, 0.0, lambda: math.hypot(*rel(o0, n.odom)[:2]) >= a.dist, timeout=a.dist / a.speed * 1.6 + 5)
    n.wait(1.5)
    if n.interrupted:
        sys.exit('the drive was cut short (tilt): no result. Use flat, clear ground and run again')
    cmd = math.hypot(*rel(o0, n.odom)[:2])
    if a.tape:
        got = float(input(f'commanded {cmd:.3f} m. Taped distance travelled (m): '))
        src = 'tape'
    elif i0 and n.icp:
        d = rel(i0, n.icp)
        got, src = math.hypot(d[0], d[1]), '/odom_icp'
    else:
        sys.exit('no /odom_icp: run with --tape and measure the distance')
    if enc:
        drive_enc(n, a, o0, t_start, cmd, got, src)
        return
    old = n.bridge_param('max_wheel_speed')
    ratio = got / cmd
    print(f'\ncommanded {cmd:.3f} m, travelled {got:.3f} m ({src}): ratio {ratio:.3f}')
    if old:
        print(f'max_wheel_speed {old:.4f} -> {old * ratio:.4f}   (rover_bridge / launch arg max_wheel_speed)')
    else:
        print(f'multiply max_wheel_speed by {ratio:.3f} (could not read the bridge parameter)')
    if not 0.5 < ratio < 1.5:
        print('WARNING: far from 1. Check pwm_limit (the bridge caps the pwm) and that ICP tracked.')


def drive_enc(n, a, o0, t_start, enc_d, got, src):
    """drive with encoders: /odom (enc_d) is the wheels' own distance."""
    scale = got / enc_d                     # true metres per encoder metre
    old_t = n.bridge_param('ticks_per_rev')
    print(f'\nencoders {enc_d:.3f} m, travelled {got:.3f} m ({src}): ratio {scale:.3f}')
    if old_t:
        print(f'ticks_per_rev {old_t:.1f} -> {old_t / scale:.1f}   (launch arg ticks_per_rev)')
    else:
        print(f'divide ticks_per_rev by {scale:.3f} (could not read the bridge parameter)')
    # steady speed: the middle half of the encoder distance, after the ramp and before the stop
    h = [(t, math.hypot(*rel(o0, (x, y, 0.0))[:2])) for t, x, y in n.odom_hist if t >= t_start]
    mid = [(t, d) for t, d in h if 0.25 * enc_d <= d <= 0.75 * enc_d]
    if len(mid) < 5 or mid[-1][0] - mid[0][0] < 0.5:
        print('too few /odom samples in the middle of the run for the speed: drive further (--dist)')
        return
    v_true = (mid[-1][1] - mid[0][1]) / (mid[-1][0] - mid[0][0]) * scale
    ratio = v_true / a.speed
    old = n.bridge_param('max_wheel_speed')
    print(f'steady speed {v_true:.3f} m/s for {a.speed:.3f} commanded: ratio {ratio:.3f}')
    if old:
        print(f'max_wheel_speed {old:.4f} -> {old * ratio:.4f}   (launch arg max_wheel_speed)')
    else:
        print(f'multiply max_wheel_speed by {ratio:.3f} (could not read the bridge parameter)')
    if not 0.5 < scale < 1.5:
        print('WARNING: the encoder distance is far off. Check ticks_per_rev is counts per WHEEL turn x4, '
              'and that the four ENC counts in /rover/status all count up driving forward.')
    if not 0.5 < ratio < 1.5:
        print('WARNING: the speed is far off. Check pwm_limit (the bridge caps the pwm).')


def spin(n, a):
    need(n, 'odom', 'R_imu')
    goal = 2 * math.pi * a.turns
    with n.lock:
        n.yaw_gyro = 0.0
    o_prev, cmd_yaw = n.odom, 0.0
    i0 = n.icp
    print(f'turning {a.turns:g} x 360 deg by the gyro at {a.rate:.2f} rad/s commanded')

    def done():
        nonlocal o_prev, cmd_yaw
        o = n.odom
        cmd_yaw += rel(o_prev, o)[2]
        o_prev = o
        return abs(n.yaw_gyro) >= goal
    t = n.drive(0.0, a.rate, done, timeout=goal / a.rate * 4 + 10)
    n.wait(1.5)
    if n.interrupted:
        sys.exit('the turn was cut short (tilt): no result. Turn on flat ground, 1 m from anything')
    cmd_yaw += rel(o_prev, n.odom)[2]
    gyro = n.yaw_gyro
    print(f'\n{t:.1f} s; gyro {math.degrees(gyro):.0f} deg, commanded (bridge /odom) {math.degrees(cmd_yaw):.0f} deg')
    if i0 and n.icp:
        print(f'/odom_icp heading change {math.degrees(rel(i0, n.icp)[2]):+.0f} deg (mod 360; 0 = a full turn)')
    if abs(gyro) < math.radians(30):
        sys.exit('the gyro barely moved: check the IMU and that the wheels turn')
    old = n.bridge_param('track_scale')
    ratio = cmd_yaw / gyro
    print(f'commanded / real = {ratio:.3f}')
    if old:
        print(f'track_scale {old:.3f} -> {old * ratio:.3f}   (rover_bridge / launch arg track_scale)')
    else:
        print(f'multiply track_scale by {ratio:.3f} (could not read the bridge parameter)')


def mounts(n, a):
    import cv2
    import gen_competition as G
    import gen_markers as GM
    from marker_localizer import tag_corners_arena
    need(n, 'image', 'K')
    fam = a.tag_family or G.TAG_FAMILY
    dic = cv2.aruco.getPredefinedDictionary(GM.FAMILIES[fam])
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detect = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers
    else:                       # OpenCV < 4.7 (JetPack's)
        prm = cv2.aruco.DetectorParameters_create()
        detect = lambda g: cv2.aruco.detectMarkers(g, dic, parameters=prm)   # noqa: E731
    black = G.MARKER_SIDE / (1 + 2 * GM.BORDER_FRACTION)
    tags = {mid: tag_corners_arena(x, y, yaw, black, G.MARKER_TOP - G.MARKER_SIDE / 2) for mid, x, y, yaw in G.MARKERS}
    from rclpy.time import Time
    from tf2_ros import TransformException
    sols = []
    print(f'looking for {fam} tags {sorted(tags)} for 6 s (rover parked on flat ground)')
    t0, last = time.time(), None
    while time.time() - t0 < 6:
        m = n.image
        if m is None or m is last:
            time.sleep(0.05)
            continue
        last = m
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if m.encoding.lower().startswith('rgb') else cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detect(gray)
        if ids is None:
            continue
        obj, imgp = [], []
        for c, i in zip(corners, ids.flatten()):
            if int(i) in tags:
                obj.append(tags[int(i)])
                imgp.append(c.reshape(4, 2))
        if not obj:
            continue
        ok, rvec, tvec = cv2.solvePnP(np.concatenate(obj), np.concatenate(imgp).astype(np.float64), n.K, n.D,
                                      flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec).ravel()
        fwd = R.T @ np.array([0.0, 0.0, 1.0])
        sols.append((C[2], math.degrees(math.asin(-fwd[2])), len(obj)))
        try:
            frame = m.header.frame_id
            T = mat(n.tf.lookup_transform('base_footprint', frame, Time()).transform)
        except TransformException as e:
            sys.exit(f'no TF base_footprint -> {m.header.frame_id}: {e}')
    if not sols:
        sys.exit('no known tag seen: face the start-zone tags from 1-3 m')
    s = np.array(sols)
    h, p = float(np.median(s[:, 0])), float(np.median(s[:, 1]))
    h_sd, p_sd = float(np.std(s[:, 0])), float(np.std(s[:, 1]))
    urdf_h = float(T[2, 3])
    urdf_p = math.degrees(math.asin(-(T[:3, :3] @ np.array([0.0, 0.0, 1.0]))[2]))
    print(f'\n{len(s)} solutions ({int(s[:, 2].max())} tags at most in one frame)')
    print(f'camera height above the floor: tags {h:.3f} m (sd {h_sd:.3f}), URDF {urdf_h:.3f} m  '
          f'(diff {h - urdf_h:+.3f})')
    print(f'camera pitch down:             tags {p:+.1f} deg (sd {p_sd:.1f}), URDF {urdf_p:+.1f} deg  '
          f'(diff {p - urdf_p:+.1f})')
    # In the sim, where the URDF is the truth, one tag at 2-3 m read 0.03 m / 2 deg off:
    # that is this method's own error, so smaller differences are not acted on.
    if abs(h - urdf_h) > 0.05:
        print(f'-> change camera_height by {h - urdf_h:+.3f} m (the localizer rejects fixes beyond 0.12 m)')
    if abs(p - urdf_p) > 3:
        print(f'-> change camera_pitch_deg by {p - urdf_p:+.1f}')
    if abs(h - urdf_h) <= 0.05 and abs(p - urdf_p) <= 3:
        print('-> mount matches the URDF within what this check can tell (0.05 m, 3 deg)')
    if s[:, 2].max() < 2:
        print('   (one tag per frame: with both tags in view the solution is tighter)')
    print('(a tag placed off its gen_competition.MARKERS spot shows up here too: measure the tags first)')


if __name__ == '__main__':
    main()
