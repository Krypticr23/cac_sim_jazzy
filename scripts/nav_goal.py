#!/usr/bin/env python3
"""
Send Nav2 a goal in ARENA coordinates and, in the sim, score the drive against
ground truth: did it arrive, how long, and how close did the rover's footprint
come to each boulder, crater and the column (from scripts/arena_layout.py).

    python3 scripts/nav_goal.py 7.7 3.6 -90               # arena x, y, heading deg
    python3 scripts/nav_goal.py 7.7 3.6 -90 --log nav.csv # + truth/map path, 2 Hz

The map frame is where the rover started (RTAB-Map's first pose); --start gives
that pose in arena coordinates (default: the sim spawn of the competition runs,
arena (1.0, 1.0) facing +x). On the real rover there is no ground truth and the
score part prints nothing.
"""

import argparse
import math
import time

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

import arena_layout as A

# rover footprint in base_footprint: frame -0.55..+0.55, folded bucket to +0.85, wheels +-0.47
FOOT = (-0.55, 0.85, -0.47, 0.47)


def rect_circle_gap(px, py, yaw, cx, cy, r):
    """Clearance between the footprint at (px, py, yaw) and a circle; < 0 = overlap."""
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx, ly = c * (cx - px) - s * (cy - py), s * (cx - px) + c * (cy - py)
    dx = max(FOOT[0] - lx, 0.0, lx - FOOT[1])
    dy = max(FOOT[2] - ly, 0.0, ly - FOOT[3])
    return math.hypot(dx, dy) - r


class Goal(Node):
    def __init__(self, a):
        super().__init__('nav_goal', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=not a.real)])
        self.a = a
        self.truth = None
        self.path = []
        self.create_subscription(TFMessage, '/ground_truth/pose', self.on_gt, 10)
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    def on_gt(self, m):
        for t in m.transforms:
            if t.child_frame_id == 'cac_rover':
                q = t.transform.rotation
                x, y = A.to_arena(t.transform.translation.x, t.transform.translation.y)
                self.truth = (x, y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def goal_msg(self):
        sx, sy, syaw = self.a.start
        syaw = math.radians(syaw)
        dx, dy = self.a.x - sx, self.a.y - sy
        c, s = math.cos(-syaw), math.sin(-syaw)
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = 'map'
        g.pose.pose.position.x, g.pose.pose.position.y = c * dx - s * dy, s * dx + c * dy
        yaw = math.radians(self.a.yaw) - syaw
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('x', type=float)
    ap.add_argument('y', type=float)
    ap.add_argument('yaw', type=float, help='deg, arena frame')
    ap.add_argument('--start', type=float, nargs=3, default=[1.0, 1.0, 0.0], metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--timeout', type=float, default=300.0, help='s of ROS time')
    ap.add_argument('--log', help='CSV of truth during the drive')
    ap.add_argument('--real', action='store_true', help='wall clock (real rover)')
    a = ap.parse_args()
    rclpy.init()
    n = Goal(a)
    if not n.client.wait_for_server(timeout_sec=60.0):
        n.get_logger().error('no navigate_to_pose action server')
        return
    t0 = n.get_clock().now().nanoseconds / 1e9
    fut = n.client.send_goal_async(n.goal_msg())
    rclpy.spin_until_future_complete(n, fut)
    gh = fut.result()
    if not gh.accepted:
        n.get_logger().error('goal rejected')
        return
    res = gh.get_result_async()
    last = 0.0
    while rclpy.ok() and not res.done():
        rclpy.spin_once(n, timeout_sec=0.1)
        now = n.get_clock().now().nanoseconds / 1e9
        if n.truth and now - last >= 0.5:
            n.path.append((now - t0, *n.truth))
            last = now
        if now - t0 > a.timeout:
            n.get_logger().warn('timeout, cancelling')
            gh.cancel_goal_async()
            break
    status = res.result().status if res.done() else GoalStatus.STATUS_CANCELED
    dt = n.get_clock().now().nanoseconds / 1e9 - t0
    ok = status == GoalStatus.STATUS_SUCCEEDED
    print(f'goal arena ({a.x:.2f}, {a.y:.2f}, {a.yaw:.0f} deg): {"SUCCEEDED" if ok else "FAILED status " + str(status)} '
          f'in {dt:.0f} s')
    if n.path:
        t, x, y, yaw = n.path[-1]
        print(f'  final truth arena ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg): '
              f'{math.hypot(x - a.x, y - a.y):.2f} m and '
              f'{abs(math.degrees(math.atan2(math.sin(yaw - math.radians(a.yaw)), math.cos(yaw - math.radians(a.yaw))))):.0f} deg off')
        things = ([('boulder', b[0], b[1], b[2]) for b in A.SCHEMATIC_BOULDERS]
                  + [('crater', c[0], c[1], c[2]) for c in A.SCHEMATIC_CRATERS]
                  + [('column', *A.COLUMN)])
        worst = []
        for kind, cx, cy, r in things:
            g = min(rect_circle_gap(px, py, pyaw, cx, cy, r) for _, px, py, pyaw in n.path)
            worst.append((g, kind, cx, cy))
        worst.sort()
        hits = [w for w in worst if w[0] < 0]
        print(f'  footprint clearance, closest 4: ' + ', '.join(f'{k} ({x:.2f},{y:.2f}) {g:+.2f} m' for g, k, x, y in worst[:4]))
        print(f'  CONTACTS: {len(hits)}' + (' -- ' + ', '.join(f'{k} ({x:.2f},{y:.2f})' for _, k, x, y in hits) if hits else ''))
        if a.log:
            with open(a.log, 'w') as f:
                f.write('t,x,y,yaw\n')
                f.writelines(f'{t:.1f},{x:.3f},{y:.3f},{yaw:.4f}\n' for t, x, y, yaw in n.path)
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
