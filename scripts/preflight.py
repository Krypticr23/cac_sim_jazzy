#!/usr/bin/env python3
"""
Preflight: is the rover ready to run? PASS / WARN / FAIL per check, before it moves.

    # with rover_autonomy.launch.py (or rover_real.launch.py) running:
    python3 scripts/preflight.py
    python3 scripts/preflight.py --sim        # against autonomy.launch.py in the sim

Listens for --secs (default 8) and checks:
  topics     every sensor and status topic is publishing at its minimum rate
  lidar      enough valid returns, nothing parked on the lens (< 0.15 m)
  camera     exposure not black / blown out; aligned depth mostly valid
  imu        gravity 9.8 +- 0.6 m/s^2 and the rover level (parked)
  bridge     serial connected, HELLO_ACK seen, not on RC, not e-stopped
  tf         base -> lidar / camera / imu, odom -> base, map -> odom, arena -> map
  tags       the localizer has a fix (else: point the camera at the start-zone tags)
  safety     /safety/status: not stuck, not tilted
  jetson     power mode, hottest thermal zone, disk free for the bags (only on a Jetson)
Exit code 0 when nothing FAILs, so a script can refuse to start the mission.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import time

import numpy as np

PASS, WARN, FAIL = 'PASS', 'WARN', 'FAIL'
CAM = '/camera/camera'


def topics(sim, lidar='assist'):
    """(name, minimum Hz, FAIL or WARN if missing). lidar: off | assist | full (see the
    launch files). The wall mask's status must run unless lidar is full; its depth only flows
    after the tag fix. With assist the lidar is a backup: a missing /scan only WARNs."""
    if sim:
        t = [('/rgbd/image', 5, FAIL), ('/rgbd/depth_image', 5, FAIL), ('/imu', 30, FAIL),
             ('/odom', 10, FAIL), ('/localization/status', 0.5, FAIL), ('/safety/status', 2, WARN),
             ('/crater/status', 0.2, WARN)]
    else:
        t = [(CAM + '/color/image_raw', 10, FAIL),
             (CAM + '/aligned_depth_to_color/image_raw', 10, FAIL), ('/imu/data', 50, FAIL), ('/odom', 10, FAIL),
             ('/rover/status', 0.5, FAIL), ('/localization/status', 0.5, FAIL),
             ('/safety/status', 2, WARN), ('/crater/status', 0.2, WARN)]
    if lidar == 'full':
        t += [('/scan', 4 if sim else 5, FAIL)] + ([] if sim else [('/odom_icp', 5, WARN)])
    else:
        if lidar == 'assist':
            t += [('/scan', 4 if sim else 5, WARN)]
        t += [('/wall_mask/status', 0.5, FAIL), ('/masked/depth', 5, WARN)]
    return t


def jetson_checks():
    out = []
    if not os.path.exists('/etc/nv_tegra_release'):
        return out
    try:
        q = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5).stdout
        mode = next((ln.split(':', 1)[1].strip() for ln in q.splitlines() if 'Power Mode' in ln), q.strip()[:40])
        out.append(('jetson power mode', PASS, mode))
    except (OSError, subprocess.SubprocessError) as e:
        out.append(('jetson power mode', WARN, f'nvpmodel failed: {e}'))
    temps = []
    for z in sorted(os.listdir('/sys/devices/virtual/thermal')):
        try:
            t = int(open(f'/sys/devices/virtual/thermal/{z}/temp').read()) / 1000
            name = open(f'/sys/devices/virtual/thermal/{z}/type').read().strip()
            temps.append((t, name))
        except (OSError, ValueError):
            pass
    if temps:
        t, name = max(temps)
        out.append(('jetson temperature', FAIL if t >= 90 else WARN if t >= 80 else PASS, f'{t:.0f} C ({name})'))
    free = shutil.disk_usage(os.path.expanduser('~')).free / 1e9
    out.append(('disk free', FAIL if free < 2 else WARN if free < 10 else PASS, f'{free:.1f} GB'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sim', action='store_true', help='sim topic names and sim time')
    ap.add_argument('--secs', type=float, default=8.0)
    ap.add_argument('--lidar', nargs='?', const='full', default='assist', choices=('off', 'assist', 'full'),
                    help='the lidar:= the rover runs with (default assist; bare --lidar = full)')
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from rclpy.time import Time
    from rosidl_runtime_py.utilities import get_message
    from tf2_ros import Buffer, TransformException, TransformListener

    rclpy.init()
    node = Node('preflight', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=a.sim)])
    tf = Buffer()
    TransformListener(tf, node)
    want = topics(a.sim, a.lidar)
    seen = {}                    # name -> [count, first wall t, last raw msg, type]
    subs = []

    def sub(name, typ):
        cls = get_message(typ)
        seen[name] = [0, None, None, cls]

        def cb(raw, n=name):
            s = seen[n]
            s[0] += 1
            s[1] = s[1] or time.monotonic()
            s[2] = raw
        subs.append(node.create_subscription(cls, name, cb, qos_profile_sensor_data, raw=True))

    # topic types are looked up as they appear (a sensor may start late)
    t_end = time.monotonic() + a.secs
    while time.monotonic() < t_end:
        types = dict(node.get_topic_names_and_types())
        for name, _, _ in want:
            if name not in seen and name in types:
                sub(name, types[name][0])
        rclpy.spin_once(node, timeout_sec=0.05)
    secs = a.secs

    res = []

    def msg(name):
        s = seen.get(name)
        return deserialize_message(s[2], s[3]) if s and s[2] is not None else None

    # ---- rates
    for name, hz, sev in want:
        s = seen.get(name)
        if not s or s[0] == 0:
            res.append((f'topic {name}', sev, 'no messages'))
            continue
        rate = s[0] / max(time.monotonic() - s[1], 1e-3) if s[0] > 1 else 0.0
        res.append((f'topic {name}', PASS if rate >= hz else WARN, f'{rate:.1f} Hz (min {hz})'))

    # ---- contents
    scan = msg('/scan')
    if scan is not None:
        r = np.asarray(scan.ranges, float)
        ok = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max)
        frac = ok.mean() if len(r) else 0
        near = int((r[ok] < 0.15).sum()) if ok.any() else 0
        res.append(('lidar returns', PASS if frac > 0.4 else WARN, f'{100 * frac:.0f} % valid'))
        res.append(('lidar lens clear', PASS if near < 5 else (FAIL if a.lidar == 'full' else WARN), f'{near} returns under 0.15 m'))
    img = msg('/rgbd/image' if a.sim else CAM + '/color/image_raw')
    if img is not None and img.height:
        px = np.frombuffer(bytes(img.data), np.uint8)
        mean = float(px.mean())
        res.append(('camera exposure', PASS if 30 < mean < 220 else WARN, f'mean level {mean:.0f} / 255'))
    dep = msg('/rgbd/depth_image' if a.sim else CAM + '/aligned_depth_to_color/image_raw')
    if dep is not None and dep.height:
        d = np.frombuffer(bytes(dep.data), np.float32 if dep.encoding == '32FC1' else np.uint16).astype(float)
        frac = float((np.isfinite(d) & (d > 0)).mean())
        res.append(('depth valid', PASS if frac > 0.4 else WARN, f'{100 * frac:.0f} % of pixels'))
    imu = msg('/imu' if a.sim else '/imu/data')
    if imu is not None:
        g = imu.linear_acceleration
        n = math.sqrt(g.x ** 2 + g.y ** 2 + g.z ** 2)
        res.append(('imu gravity', PASS if abs(n - 9.81) < 0.6 else FAIL, f'{n:.2f} m/s^2'))
    st = msg('/rover/status')
    if st is not None:
        t = st.data
        bad = [w for w in ('DISCONNECTED', 'no HELLO_ACK', 'RC MANUAL', 'estop') if w in t]
        res.append(('bridge', FAIL if bad else PASS, t[:90]))
    loc = msg('/localization/status')
    if loc is not None:
        s = json.loads(loc.data)
        age = s.get('last_fix_age')
        if not s.get('initialized'):
            res.append(('tag fix', WARN, f'not anchored yet ({s.get("pending_candidates", 0)} candidates): '
                                         'point the camera at the start-zone tags'))
        else:
            res.append(('tag fix', PASS if age is not None and age < 10 else WARN,
                        f'{s.get("fixes")} fixes, last {age} s ago'))
    saf = msg('/safety/status')
    if saf is not None:
        s = json.loads(saf.data)
        res.append(('safety', PASS if s.get('ok') and s.get('tilt') == 'ok' else FAIL,
                    f'stuck {s.get("stuck")}, tilt {s.get("tilt_deg")} deg ({s.get("tilt")})'))
        if s.get('tilt_deg') is not None and s['tilt_deg'] > 5:
            res.append(('parked level', WARN, f'{s["tilt_deg"]} deg: IMU mount, or not on flat ground'))

    # ---- TF
    base = 'base_link'
    cam_frame = img.header.frame_id if img is not None else None
    links = ([(base, scan.header.frame_id if scan is not None else 'lidar_link', FAIL if a.lidar == 'full' else WARN)] if a.lidar != 'off' else []) + [
             (base, cam_frame or 'camera_color_optical_frame', FAIL),
             (base, imu.header.frame_id if imu is not None else 'imu_link', WARN),
             ('odom', 'base_footprint', FAIL), ('map', 'odom', FAIL), ('arena', 'map', WARN)]
    for parent, child, sev in links:
        try:
            tr = tf.lookup_transform(parent, child, Time()).transform.translation
            res.append((f'tf {parent} -> {child}', PASS, f'({tr.x:.2f}, {tr.y:.2f}, {tr.z:.2f})'))
        except TransformException as e:
            res.append((f'tf {parent} -> {child}', sev, str(e).split('.')[0][:80]))

    res += jetson_checks()
    node.destroy_node()
    rclpy.shutdown()

    w = max(len(r[0]) for r in res)
    for name, lvl, txt in res:
        print(f'{lvl}  {name:{w}}  {txt}')
    n = {k: sum(1 for r in res if r[1] == k) for k in (PASS, WARN, FAIL)}
    print(f'\n{n[PASS]} pass, {n[WARN]} warn, {n[FAIL]} fail ({secs:.0f} s of listening)')
    print('READY' if n[FAIL] == 0 else 'NOT READY: fix the FAILs first')
    raise SystemExit(1 if n[FAIL] else 0)


if __name__ == '__main__':
    main()
