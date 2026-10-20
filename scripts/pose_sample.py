#!/usr/bin/env python3
"""
Sample every pose estimate at once and score each against ground truth.

    python3 scripts/pose_sample.py --out /tmp/poses.txt

WHY SIMULTANEOUS. The interesting quantity is how far each estimator has
drifted from truth at the same instant. Reading them one at a time with
separate `ros2 topic echo` calls samples a moving rover at four different
moments, which on a 0.25 m/s tour smears tens of centimetres into the
comparison -- the same order as the errors being measured. This node latches
one message from each source and only then reports.

FRAMES, AND THE TRAP IN THEM. `/odom` and `/odometry/filtered` are in the
`odom` frame, and RTAB-Map's `map` frame is anchored on the rover's pose at
RTAB-Map startup. Both are therefore offset from arena coordinates by the
spawn pose, NOT zeroed on the arena origin. Pass --spawn if you spawned
somewhere other than (1.0, 2.5).

A 2026-08-30 measurement reported metre-scale divergence by
comparing odom-frame values directly against world ground truth without adding
this offset. The divergence there turned out to be real anyway (it was phantom
motion from a wedging event), but the comparison as written was wrong, and it
is an easy mistake to repeat. This script adds the offset for you and prints
both frames so the raw numbers stay visible.
"""

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: F401  (documents intent)
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PoseSample(Node):
    def __init__(self, spawn):
        super().__init__('pose_sample')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.spawn = spawn
        self.truth = None
        self.odom = None
        self.ekf = None

        # Ground truth arrives as a Pose_V bridged to TFMessage, not Odometry.
        self.create_subscription(TFMessage, '/ground_truth/pose', self.on_truth,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odometry/filtered', self.on_ekf, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def on_truth(self, msg):
        for tr in msg.transforms:
            if tr.child_frame_id == 'cac_rover':
                t = tr.transform.translation
                self.truth = (t.x, t.y, yaw_of(tr.transform.rotation))

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_ekf(self, msg):
        p = msg.pose.pose
        self.ekf = (p.position.x, p.position.y, yaw_of(p.orientation))

    def map_pose(self):
        """map -> base_footprint, i.e. RTAB-Map's corrected estimate."""
        try:
            tr = self.tf_buffer.lookup_transform('map', 'base_footprint',
                                                 rclpy.time.Time()).transform
            return (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
        except Exception:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help='also write the report here')
    ap.add_argument('--spawn', nargs=2, type=float, default=[2.05, -1.0],
                    help='arena coords of the spawn = the odom/map frame origin')
    ap.add_argument('--timeout', type=float, default=20.0)
    args = ap.parse_args()

    rclpy.init()
    node = PoseSample(tuple(args.spawn))

    # Wait until every source has produced at least one sample, so the report
    # is a genuine simultaneous snapshot rather than a partial one.
    #
    # The timeout is deliberately on the WALL clock, not on node.get_clock().
    # This node runs with use_sim_time, so get_clock() reads 0 until the first
    # /clock message lands. A deadline computed from it before that point is
    # 0 + timeout, which the very next reading (already tens of sim-seconds in)
    # blows straight past -- the loop then exits on iteration one, before any
    # subscription callback has fired, and reports "NO GROUND TRUTH" on a
    # perfectly healthy stack. Wall time has no such discontinuity.
    deadline = time.monotonic() + args.timeout
    mp = None
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        mp = node.map_pose()
        have_all = node.truth and node.odom and node.ekf and mp
        if have_all or time.monotonic() > deadline:
            break

    sx, sy = node.spawn
    lines = []
    if not node.truth:
        lines.append('NO GROUND TRUTH -- is sim.launch.py up?')
    else:
        tx, ty, tyaw = node.truth
        lines.append(f'ground truth (arena)      x {tx:8.3f}  y {ty:8.3f}  '
                     f'yaw {math.degrees(tyaw):7.1f} deg')
        lines.append(f'spawn offset applied      ({sx}, {sy})')
        lines.append('')
        for label, pose in (('wheel /odom', node.odom),
                            ('EKF /odometry/filtered', node.ekf),
                            ('RTAB-Map map->base_footprint', mp)):
            if pose is None:
                lines.append(f'{label:30s} UNAVAILABLE')
                continue
            px, py, pyaw = pose
            ax, ay = px + sx, py + sy
            err = math.hypot(ax - tx, ay - ty)
            dyaw = math.degrees((pyaw - tyaw + math.pi) % (2 * math.pi) - math.pi)
            lines.append(f'{label:30s} raw ({px:7.3f}, {py:7.3f}) -> '
                         f'arena ({ax:7.3f}, {ay:7.3f})  err {err:6.3f} m  '
                         f'dyaw {dyaw:6.1f} deg')

    report = '\n'.join(lines)
    print(report)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(report + '\n')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
