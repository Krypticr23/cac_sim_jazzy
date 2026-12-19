#!/usr/bin/env python3
"""
Record an autonomy run as a video: a top-down camera over the whole arena,
the rover's own RealSense view inset, and the mission's time / cycle / state
written on it.

    # in the run's environment (same ROS_DOMAIN_ID, GZ_PARTITION, GZ_IP):
    ~/cac_ws/yolo_venv/bin/python scripts/record_run.py --out ~/cac_runs/videos/random_1.mp4 \
        --run-dir ~/cac_runs/videos/random_1

The overhead camera is spawned into the running world (no world file changes).
Every rendered frame (10 Hz sim time) becomes one video frame at --fps, so
--fps 40 plays at 4x. Recording ends when the mission reports DONE / FAILED,
when RUN_DIR/result.json appears, or after --max-s sim seconds.
H.264 through the ffmpeg that imageio-ffmpeg bundles (plays on phones).
"""

import argparse
import json
import math
import os
import subprocess
import threading
import time

import cv2
import numpy as np

W, H, HZ = 1280, 720, 10
CAM_Z = 8.0                    # m above the arena centre: 9.6 x 5.4 m in view
HFOV = 2 * math.atan(4.8 / CAM_Z)
WORLD = 'cac_arena'

CAM_SDF = f"""<sdf version="1.9"><model name="overhead_cam"><static>true</static>
<link name="link"><sensor name="cam" type="camera"><update_rate>{HZ}</update_rate><always_on>true</always_on>
<topic>overhead_cam</topic><camera><horizontal_fov>{HFOV:.4f}</horizontal_fov>
<image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
<clip><near>0.5</near><far>30</far></clip></camera></sensor></link></model></sdf>"""


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-dir', default='')
    ap.add_argument('--fps', type=float, default=40.0, help='video fps; 40 = 4x real time')
    ap.add_argument('--max-s', type=float, default=700.0, help='sim seconds')
    ap.add_argument('--title', default='')
    ap.add_argument('--camera-topic', default='/rgbd/image', help='rover camera for the inset (team sim: /camera)')
    ap.add_argument('--status-topic', default='/mission/status', help='mission JSON (team sim: /mission_status)')
    ap.add_argument('--stop-states', nargs='+', default=['DONE', 'FAILED', 'COMPLETE'])
    a = ap.parse_args()

    from gz.transport13 import Node as GzNode
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    from gz.msgs10.boolean_pb2 import Boolean
    gz = GzNode()
    t0 = time.time()
    while f'/world/{WORLD}/create' not in gz.service_list():
        if time.time() - t0 > 180:
            raise SystemExit('no Gazebo world')
        time.sleep(1)
    ef = EntityFactory(sdf=CAM_SDF)
    # yaw 90 deg looking straight down: world +x to the right, +y (north) up
    ef.pose.position.z = CAM_Z
    ef.pose.orientation.w, ef.pose.orientation.x, ef.pose.orientation.y, ef.pose.orientation.z = \
        quat(0, math.pi / 2, math.pi / 2)
    ok, rep = gz.request(f'/world/{WORLD}/create', ef, EntityFactory, Boolean, 10000)
    if not (ok and rep.data):
        raise SystemExit('overhead camera spawn failed')

    lock = threading.Lock()
    frames = []                     # (sim t, rgb ndarray), drained by the writer loop
    gz.subscribe(GzImage, '/overhead_cam', lambda m: (lock.acquire(), frames.append(
        (m.header.stamp.sec + m.header.stamp.nsec * 1e-9,
         np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3).copy())), lock.release()))

    # ROS side: mission status + the rover camera, best effort
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node('run_recorder')
    st = {'status': {}, 'rover': None}
    def on_status(m):
        d = json.loads(m.data)
        if 'summary' in d:          # the team sim's mission_state_machine
            sm = d.get('summary') or {}
            d = {'state': d.get('state'), 't': sm.get('run_time_sec', 0), 'cycle': sm.get('cycles_started', 0),
                 'cycles_done': sm.get('cycles_ok', 0), 'events': [['note', 0, d.get('note') or '']]}
        st['status'] = d
    node.create_subscription(String, a.status_topic, on_status, 10)

    def on_rover(m):
        if m.encoding in ('rgb8', 'bgr8'):
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            st['rover'] = img[..., ::-1] if m.encoding == 'rgb8' else img
    node.create_subscription(Image, a.camera_topic, on_rover, qos_profile_sensor_data)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    import imageio_ffmpeg
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo',
                           '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(a.fps), '-i', '-',
                           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '26', '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    n, done_at, t_first = 0, None, None
    font = cv2.FONT_HERSHEY_SIMPLEX
    try:
        while True:
            with lock:
                batch, frames[:] = frames[:], []
            if not batch:
                time.sleep(0.02)
            for ts, rgb in batch:
                t_first = t_first if t_first is not None else ts
                img = np.ascontiguousarray(rgb[..., ::-1])
                rv = st['rover']
                if rv is not None:
                    inset = cv2.resize(rv, (384, 217))
                    img[10:227, W - 394:W - 10] = inset
                    cv2.rectangle(img, (W - 395, 9), (W - 9, 228), (255, 255, 255), 1)
                    cv2.putText(img, 'rover camera', (W - 388, 222), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                s = st['status']
                lines = [a.title,
                         f"mission t {s.get('t', 0):5.0f} s   cycle {s.get('cycle', 0)}   done {s.get('cycles_done', 0)}"
                         f"   {s.get('state', '-')}"]
                ev = s.get('events') or []
                if ev:
                    e = ev[-1]
                    lines.append(f'{e[0]}: {e[2]}'[:110] if isinstance(e, list) and len(e) > 2 else str(e)[:110])
                cv2.rectangle(img, (0, H - 86), (W, H), (0, 0, 0), -1)
                for i, ln in enumerate(lines):
                    cv2.putText(img, ln, (12, H - 62 + 25 * i), font, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, f'{a.fps / HZ:.0f}x', (12, 30), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                ff.stdin.write(img.tobytes())
                n += 1
                state = s.get('state')
                if done_at is None and (state in a.stop_states
                                        or (a.run_dir and os.path.exists(os.path.join(a.run_dir, 'result.json')))):
                    done_at = ts
                if (done_at is not None and ts - done_at > 4.0) or ts - t_first > a.max_s:
                    raise StopIteration
    except (StopIteration, KeyboardInterrupt):
        pass
    finally:
        ff.stdin.close()
        ff.wait()
        print(f'{n} frames -> {a.out}', flush=True)
        rclpy.shutdown()


if __name__ == '__main__':
    main()
