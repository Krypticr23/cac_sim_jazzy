#!/usr/bin/env python3
"""
Remote waypoint commander: type where the rover should go, Nav2 takes it there.

    python3 scripts/waypoints.py                    # sim
    python3 scripts/waypoints.py --real             # real rover, from the control laptop
    python3 scripts/waypoints.py --start 1.2 0.8 90 # where the rover started, arena x y deg

At the prompt:

    go berm                     a named waypoint from config/waypoints.yaml
    go 7.7 3.6 -90              arena x, y, heading in degrees
    go excavation dig_lane      several in a row (NavigateThroughPoses)
    stop                        cancel the current goal (the rover stops)
    where                       current pose, arena frame
    list                        named waypoints
    quit

Goals are in ARENA coordinates (scripts/arena_layout.py). Nav2 works in the
map frame, which RTAB-Map puts where the rover started, so --start must give
that pose in arena coordinates; the default is the sim spawn of the
competition runs. Needs launch/nav.launch.py up (and RTAB-Map under it).

RULEBOOK. Typing a goal is TELEROBOTIC operation, not autonomy. It is legal
any time during a run, but while it is in use the team is not hands-free:
  * Travel Automation (300) says "should not architect a point and traverse
    approach", so a goal typed here never earns travel points.
  * Excavation & Dump (200) allows remote control to reach the excavation
    zone, and ONE remote travel between excavation and construction zones;
    each further one costs 50 points.
  * Full Autonomy (600) allows none at all.
  * After a failed autonomy attempt, announce the failure to the judges
    BEFORE sending anything from here.
Use it for testing, for the remote legs the rules allow, and as the fallback
after an announced autonomy failure.
"""

import argparse
import math
import os
import threading

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateThroughPoses
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(HERE, '..', 'config', 'waypoints.yaml')
STATUS = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_ABORTED: 'ABORTED',
          GoalStatus.STATUS_CANCELED: 'CANCELED'}


class Commander(Node):
    def __init__(self, a):
        super().__init__('waypoints', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=not a.real)])
        self.start = (a.start[0], a.start[1], math.radians(a.start[2]))
        self.client = ActionClient(self, NavigateThroughPoses, 'navigate_through_poses')
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.handle = None              # goal in progress

    # arena <-> map: map is the start pose
    def to_map(self, x, y, yaw):
        sx, sy, syaw = self.start
        c, s = math.cos(syaw), math.sin(syaw)
        dx, dy = x - sx, y - sy
        return c * dx + s * dy, -s * dx + c * dy, yaw - syaw

    def to_arena(self, x, y, yaw):
        sx, sy, syaw = self.start
        c, s = math.cos(syaw), math.sin(syaw)
        return sx + c * x - s * y, sy + s * x + c * y, yaw + syaw

    def where(self):
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', Time(), Duration(seconds=1.0))
        except Exception as e:                          # noqa: BLE001 - any TF failure
            return None, str(e)
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return self.to_arena(t.transform.translation.x, t.transform.translation.y, yaw), None

    def go(self, targets):
        """targets: [(name, x, y, yaw_deg)] in arena coordinates."""
        goal = NavigateThroughPoses.Goal()
        for _, x, y, yaw in targets:
            mx, my, myaw = self.to_map(x, y, math.radians(yaw))
            p = PoseStamped()
            p.header.frame_id = 'map'
            p.pose.position.x, p.pose.position.y = mx, my
            p.pose.orientation.z, p.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
            goal.poses.append(p)
        names = ' -> '.join(n for n, *_ in targets)
        fut = self.client.send_goal_async(goal)
        fut.add_done_callback(lambda f: self.on_accept(f, names))

    def on_accept(self, fut, names):
        h = fut.result()
        if not h.accepted:
            print(f'\n[{names}] rejected by Nav2')
            return
        self.handle = h
        print(f'\n[{names}] accepted, driving')
        h.get_result_async().add_done_callback(lambda f: self.on_result(f, h, names))

    def on_result(self, fut, h, names):
        if self.handle is h:
            self.handle = None
        st = fut.result().status
        pose, _ = self.where()
        at = f', now at arena ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)' if pose else ''
        print(f'\n[{names}] {STATUS.get(st, "status " + str(st))}{at}\n> ', end='', flush=True)

    def stop(self):
        if self.handle is None:
            print('nothing to stop')
            return
        self.handle.cancel_goal_async()
        print('cancel sent')


def parse_targets(words, named):
    """'berm', '7.7 3.6 -90', or a mix: 'excavation 7.7 3.4 -90 berm'."""
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if w in named:
            out.append((w, *named[w]))
            i += 1
            continue
        try:
            x, y, yaw = (float(v) for v in words[i:i + 3])
        except ValueError:
            raise ValueError(f'"{w}" is not a waypoint name or "x y heading_deg"') from None
        out.append((f'({x:g},{y:g})', x, y, yaw))
        i += 3
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', type=float, nargs=3, default=[1.0, 1.0, 0.0], metavar=('X', 'Y', 'YAW'),
                    help='start pose in arena coordinates, deg')
    ap.add_argument('--file', default=DEFAULT_FILE, help='named waypoints YAML')
    ap.add_argument('--real', action='store_true', help='wall clock (real rover)')
    a = ap.parse_args()
    with open(a.file) as f:
        named = {k: tuple(float(v) for v in xyz) for k, xyz in yaml.safe_load(f)['waypoints'].items()}

    rclpy.init()
    n = Commander(a)
    spin = threading.Thread(target=rclpy.spin, args=(n,), daemon=True)
    spin.start()
    print('waiting for Nav2 (navigate_through_poses)...')
    if not n.client.wait_for_server(timeout_sec=60.0):
        print('no navigate_through_poses action server; is launch/nav.launch.py up?')
        rclpy.try_shutdown()
        return
    print('ready. go <name | x y deg> ... | stop | where | list | quit')
    while True:
        try:
            words = input('> ').split()
        except (EOFError, KeyboardInterrupt):
            break
        if not words:
            continue
        cmd, rest = words[0], words[1:]
        if cmd in ('quit', 'exit', 'q'):
            break
        elif cmd == 'stop':
            n.stop()
        elif cmd == 'list':
            for k, (x, y, yaw) in named.items():
                print(f'  {k:12s} ({x:.2f}, {y:.2f}, {yaw:.0f} deg)')
        elif cmd == 'where':
            pose, err = n.where()
            print(f'arena ({pose[0]:.2f}, {pose[1]:.2f}, {math.degrees(pose[2]):.0f} deg)' if pose
                  else f'no map -> base_footprint: {err}')
        elif cmd == 'go' and rest:
            try:
                targets = parse_targets(rest, named)
            except ValueError as e:
                print(e)
                continue
            if n.handle is not None:
                print('a goal is still running; it is replaced by this one')
            n.go(targets)
        else:
            print('go <name | x y deg> ... | stop | where | list | quit')
    if n.handle is not None:
        n.stop()
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
