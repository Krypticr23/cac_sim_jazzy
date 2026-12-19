#!/usr/bin/env python3
"""
The line the rover has actually driven, for RViz: /trail (nav_msgs/Path).

    python3 scripts/trail_publisher.py [--ros-args -p use_sim_time:=true]
    (started by autonomy.launch.py and rover_autonomy.launch.py)

Samples TF frame -> base_footprint (default map) at `rate` Hz and appends a pose
whenever the rover has moved `min_step` m or turned 10 deg since the last one.
Latched (transient local), so RViz opened late still gets the whole line.

The trail is in the map frame, i.e. the pose as the autonomy stack believes it.
A trail that jumps is the map frame being corrected (a loop closure or the
marker anchor), not the rover jumping.
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


class Trail(Node):
    def __init__(self):
        super().__init__('trail_publisher')
        p = self.declare_parameter
        self.frame = p('frame', 'map').value
        self.base = p('base_frame', 'base_footprint').value
        self.min_step = p('min_step', 0.05).value
        self.max_poses = p('max_poses', 20000).value
        self.tf = Buffer(cache_time=Duration(seconds=10))
        TransformListener(self.tf, self)
        self.path = Path()
        self.path.header.frame_id = self.frame
        self.last = None
        self.pub = self.create_publisher(Path, '/trail', QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0 / p('rate', 4.0).value, self.tick)

    def tick(self):
        try:
            t = self.tf.lookup_transform(self.frame, self.base, Time())
        except TransformException:
            return
        x, y = t.transform.translation.x, t.transform.translation.y
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if self.last is not None:
            lx, ly, lyaw = self.last
            turned = abs(math.atan2(math.sin(yaw - lyaw), math.cos(yaw - lyaw)))
            if math.hypot(x - lx, y - ly) < self.min_step and turned < math.radians(10):
                return
        self.last = (x, y, yaw)
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = self.frame, t.header.stamp
        ps.pose.position.x, ps.pose.position.y = x, y
        ps.pose.orientation = q
        self.path.poses.append(ps)
        del self.path.poses[:-self.max_poses]
        self.path.header.stamp = t.header.stamp
        self.pub.publish(self.path)


def main():
    rclpy.init()
    node = Trail()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
