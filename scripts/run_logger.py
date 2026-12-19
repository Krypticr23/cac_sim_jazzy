#!/usr/bin/env python3
"""
Log one autonomy run for the report (run_report.py), on the rover or in the sim.

    python3 run_logger.py --ros-args -p run_dir:=~/cac_runs/real/2026-12-20_1430
    # or: rover_autonomy.launch.py record:=true   (run dir ~/cac_runs/real/<date_time>)

RUN_DIR/log.jsonl, one JSON object per line, {"t": s, "k": kind, ...}:
  mission    /mission/status, each time state / cycle / events change
  safety     /safety/status, once a second and on every change of stuck / tilt / jumps
  loc        /localization/status, once a second
  bridge     /rover/status, every 5 s
  pose       TF arena -> base_footprint, 2 Hz (the estimated path)
  tagfix     /localization/marker_pose vs the estimate at that moment: how far the
             fused pose is from what the tags alone say (the localisation error
             proxy; on the real rover there is no ground truth)
  frame      a colour frame saved as RUN_DIR/frames/<t>.jpg every --frame-every s
             (YOLO training data from every run, see cac_yolo bag_to_frames.py)
"""

import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RunLogger(Node):
    def __init__(self):
        super().__init__('run_logger')
        g = lambda n, d: self.declare_parameter(n, d).value     # noqa: E731
        self.dir = os.path.expanduser(g('run_dir', time.strftime('~/cac_runs/real/%Y-%m-%d_%H%M%S')))
        self.frame_every = g('frame_every', 1.0)
        os.makedirs(os.path.join(self.dir, 'frames'), exist_ok=True)
        self.f = open(os.path.join(self.dir, 'log.jsonl'), 'a', buffering=1)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.last = {}
        self.last_frame = -1e9
        self.create_subscription(String, '/mission/status', self.on_mission, 10)
        self.create_subscription(String, '/safety/status', self.on_safety, 10)
        self.create_subscription(String, '/localization/status', lambda m: self.every('loc', m, 1.0), 10)
        self.create_subscription(String, '/rover/status', lambda m: self.every('bridge', m, 5.0, raw=True), 10)
        self.create_subscription(PoseStamped, '/localization/marker_pose', self.on_tag, 10)
        self.create_subscription(Image, g('image_topic', '/camera/camera/color/image_raw'), self.on_image,
                                 qos_profile_sensor_data)
        self.create_timer(0.5, self.on_pose)
        self.get_logger().info(f'logging to {self.dir}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def write(self, kind, **kw):
        self.f.write(json.dumps({'t': round(self.now(), 2), 'k': kind, **kw}) + '\n')

    def every(self, kind, m, secs, raw=False):
        t = self.now()
        if t - self.last.get(kind, -1e9) >= secs:
            self.last[kind] = t
            self.write(kind, data=m.data if raw else json.loads(m.data))

    def on_mission(self, m):
        s = json.loads(m.data)
        ev = s.get('events') or [None]
        key = (s.get('state'), s.get('cycle'), json.dumps(ev[-1]), s.get('cycles_done'))
        if key != self.last.get('mission_key'):
            self.last['mission_key'] = key
            self.write('mission', data=s)

    def on_safety(self, m):
        s = json.loads(m.data)
        key = (s.get('stuck'), s.get('tilt'), s.get('map_jumps'), s.get('anchor_jumps'))
        t = self.now()
        if key != self.last.get('safety_key') or t - self.last.get('safety', -1e9) >= 1.0:
            self.last['safety_key'], self.last['safety'] = key, t
            s.pop('events', None)          # they are in the mission's own event list
            self.write('safety', data=s)

    def est(self, stamp=None):
        try:
            tr = self.tf.lookup_transform('arena', 'base_footprint', stamp or Time()).transform
        except TransformException:
            return None
        return [round(tr.translation.x, 3), round(tr.translation.y, 3), round(yaw_of(tr.rotation), 3)]

    def on_pose(self):
        p = self.est()
        if p:
            self.write('pose', p=p)

    def on_tag(self, m):
        tag = [m.pose.position.x, m.pose.position.y, yaw_of(m.pose.orientation)]
        est = self.est(Time.from_msg(m.header.stamp)) or self.est()
        if est:
            d = math.hypot(tag[0] - est[0], tag[1] - est[1])
            dyaw = math.degrees(math.atan2(math.sin(tag[2] - est[2]), math.cos(tag[2] - est[2])))
            self.write('tagfix', tag=[round(v, 3) for v in tag], est=est, err_m=round(d, 3), err_deg=round(dyaw, 1))

    def on_image(self, m):
        t = self.now()
        if self.frame_every <= 0 or t - self.last_frame < self.frame_every:
            return
        self.last_frame = t
        try:
            import cv2
            import numpy as np
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
            if m.encoding.lower().startswith('rgb'):
                img = img[..., ::-1]
            name = f'{t:.1f}.jpg'
            cv2.imwrite(os.path.join(self.dir, 'frames', name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.write('frame', file=name)
        except Exception as e:                 # never let a frame stop the log
            self.get_logger().warn(f'frame not saved: {e}', throttle_duration_sec=30)


def main():
    rclpy.init()
    n = RunLogger()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        n.f.close()


if __name__ == '__main__':
    main()
