#!/usr/bin/env python3
"""
YOLO obstacle detector on the RealSense, the robot's BACKUP to the map.

Runs a YOLO model on /rgbd/image, takes the depth under each box, projects it
to 3D, puts it in the map frame through TF, and keeps a running list of
obstacles (detections within MERGE_R of each other are one obstacle, and an
obstacle is reported once it has been seen MIN_HITS times).

    ~/cac_ws/yolo_venv/bin/python scripts/yolo_obstacles.py
    ~/cac_ws/yolo_venv/bin/python scripts/yolo_obstacles.py --weights team_rocks.pt

Default weights are YOLO-World (open vocabulary) prompted with rock/boulder
words, because COCO has no rock class and the team's own model is not in this
repo. Pass --weights for a trained detector; --classes is then ignored.

Publishes
  /yolo/image          annotated camera image
  /yolo/obstacles      sensor_msgs/PointCloud2, map frame, one point per obstacle
  /yolo/markers        visualization_msgs/MarkerArray, for RViz
and with --log, a CSV of every candidate obstacle (x, y, z in map, hits),
rewritten on each frame so a killed run still leaves it behind.

It runs in the yolo_venv (ultralytics + CUDA torch, numpy < 2 so cv_bridge
still works); ROS comes in through --system-site-packages.
"""

import argparse
import csv
import math
import os

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros
import tf2_geometry_msgs  # noqa: F401  registers PointStamped with tf2

MERGE_R = 0.35        # m: detections closer than this are the same obstacle
MIN_HITS = 3          # seen this often before it is reported
DEPTH_MIN, DEPTH_MAX = 0.4, 6.0   # m, the D455 clip and where boxes get unreliable


class YoloObstacles(Node):
    def __init__(self, args):
        super().__init__('yolo_obstacles',
                         parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
        from ultralytics import YOLO, settings
        # YOLO-World fetches a 338 MB CLIP model into weights_dir, which
        # otherwise lands in whatever directory this was started from
        settings.update({'weights_dir': os.path.dirname(os.path.abspath(os.path.expanduser(args.weights)))})
        self.model = YOLO(args.weights)
        if 'world' in args.weights:
            self.model.set_classes(args.classes)
        self.conf = args.conf
        self.frame = args.map_frame
        self.bridge = CvBridge()
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf, self)
        self.K = None
        self.obstacles = []          # [x, y, z, hits, label]
        self.create_subscription(CameraInfo, '/rgbd/camera_info', self.on_info, qos_profile_sensor_data)
        rgb = Subscriber(self, Image, '/rgbd/image', qos_profile=qos_profile_sensor_data)
        dep = Subscriber(self, Image, '/rgbd/depth_image', qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([rgb, dep], 5, 0.03)
        self.sync.registerCallback(self.on_frame)
        self.pub_img = self.create_publisher(Image, '/yolo/image', 2)
        self.pub_pts = self.create_publisher(PointCloud2, '/yolo/obstacles', 2)
        self.pub_mk = self.create_publisher(MarkerArray, '/yolo/markers', 2)
        self.log = args.log
        self.busy = False
        self.get_logger().info(f'YOLO ready: {args.weights}, classes {args.classes}')

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def on_frame(self, rgb, dep):
        if self.K is None or self.busy:
            return
        self.busy = True
        try:
            self.process(rgb, dep)
        finally:
            self.busy = False

    def process(self, rgb, dep):
        img = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
        depth = self.bridge.imgmsg_to_cv2(dep, 'passthrough').astype(np.float32)
        if dep.encoding == '16UC1':
            depth /= 1000.0
        res = self.model.predict(img, conf=self.conf, verbose=False)[0]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        for box, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            x0, y0, x1, y1 = box.astype(int)
            # depth from the middle half of the box: the edges catch background
            mx, my = (x1 - x0) // 4, (y1 - y0) // 4
            patch = depth[y0 + my:y1 - my + 1, x0 + mx:x1 - mx + 1]
            patch = patch[np.isfinite(patch) & (patch > DEPTH_MIN) & (patch < DEPTH_MAX)]
            if patch.size < 10:
                continue
            z = float(np.median(patch))
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            p = PointStamped()
            p.header = rgb.header
            p.point.x, p.point.y, p.point.z = (u - cx) * z / fx, (v - cy) * z / fy, z
            try:
                q = self.tf.transform(p, self.frame, timeout=rclpy.duration.Duration(seconds=0.1))
            except Exception:
                continue
            self.add(q.point.x, q.point.y, q.point.z, res.names[int(cls)])
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(res.plot(), 'bgr8', header=rgb.header))
        self.publish(rgb.header.stamp)

    def add(self, x, y, z, label):
        for o in self.obstacles:
            if math.hypot(o[0] - x, o[1] - y) < MERGE_R:
                n = o[3]
                o[0], o[1], o[2] = (o[0] * n + x) / (n + 1), (o[1] * n + y) / (n + 1), (o[2] * n + z) / (n + 1)
                o[3] += 1
                return
        self.obstacles.append([x, y, z, 1, label])

    def confirmed(self):
        return [o for o in self.obstacles if o[3] >= MIN_HITS]

    def publish(self, stamp):
        obs = self.confirmed()
        h = Header(stamp=stamp, frame_id=self.frame)
        pts = np.array([o[:3] for o in obs], dtype=np.float32).reshape(-1, 3)
        fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                  for i, n in enumerate('xyz')]
        self.pub_pts.publish(PointCloud2(header=h, height=1, width=len(pts), fields=fields,
                                         is_bigendian=False, point_step=12, row_step=12 * len(pts),
                                         data=pts.tobytes(), is_dense=True))
        ma = MarkerArray()
        ma.markers.append(Marker(header=h, action=Marker.DELETEALL))
        for i, o in enumerate(obs):
            m = Marker(header=h, ns='yolo', id=i, type=Marker.CYLINDER, action=Marker.ADD)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = o[0], o[1], 0.2
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.3
            m.scale.z = 0.4
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.8, 0.8
            ma.markers.append(m)
            t = Marker(header=h, ns='yolo_label', id=i, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = o[0], o[1], 0.6
            t.pose.orientation.w = 1.0
            t.scale.z = 0.15
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.text = f'{o[4]} x{o[3]}'
            ma.markers.append(t)
        self.pub_mk.publish(ma)
        if self.log:
            with open(self.log, 'w') as f:
                w = csv.writer(f)
                w.writerow(['x', 'y', 'z', 'hits', 'label'])
                w.writerows(self.obstacles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', default=os.path.expanduser('~/cac_ws/yolo_models/yolov8s-worldv2.pt'))
    ap.add_argument('--classes', nargs='+', default=['rock', 'boulder', 'stone', 'large rock'])
    ap.add_argument('--conf', type=float, default=0.10)
    ap.add_argument('--map-frame', default='map')
    ap.add_argument('--log', help='CSV of candidate obstacles, rewritten every frame')
    args = ap.parse_args()
    rclpy.init()
    node = YoloObstacles(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
