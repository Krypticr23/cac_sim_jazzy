#!/usr/bin/env python3
"""
Dig -> carry -> pour with the 4-servo arm (cac_bot arm:=servo), scored from
Gazebo ground truth.

    ros2 launch cac_sim servo_arm_sim.launch.py          # sim + driver + this
    ros2 run cac_sim servo_dig_demo.py --cycles 2       # into a running sim

Needs bot_arm's servo_driver (backend gazebo) running: the arm is moved only by
pose names on /arm/pose (bot_arm config/servos.yaml), so the driver's ramp and
collision checks are the same as on the robot.

  1. stow, then spawn a bed of sand grains (boxes, one Gazebo model each) just
     ahead of where the collector's teeth will be in the dig pose; lift
  2. carry, dig (collector floor 15 mm under grade), drive forward --push m
  3. curl, raise, carry, lift (over the hopper, teeth up), pour (upside down), lift,
     back off --push m; repeat from 2 for --cycles
  4. unload: open the front gate (0.13 m) for 6 s, close it, stow
  5. count every grain at each step: in the hopper / still in the collector / on the ground
     (in the robot's frame, from /world/<w>/pose/info)

ALL PHYSICS, NOTHING SCRIPTED. The dig pose runs the collector's floor 15 mm
under grade: it passes through the terrain (collide bitmask), the grains do not,
so driving forward slides them over the ground into the tray; the curl (wrist
up, in place) brings the floor up under them. With the floor ON grade, the
grains met its edge and were bulldozed instead (2026-12-20).

Grains are rigid boxes: a count is not a volume, and real sand flows where
boxes jam (see gen_sand.py's header). The rover pose is ground truth: this is a
demo harness, not autonomy.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import rclpy
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64, String



try:
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    sys.path.insert(0, os.path.join(get_package_prefix('bot_arm'), 'lib', 'bot_arm'))
    import arm_model   # noqa: E402
    import servo_lib   # noqa: E402
except Exception as e:  # noqa: BLE001
    sys.exit(f'bot_arm not found ({e}); build ~/cac_ws/src/bot_arm')

BASE_H = 0.15                 # base_link (CAD origin) above base_footprint
# hopper interior in base_footprint (CAD x -145.6..154.6, y -113.3..189.7)
HOPPER = ((-0.113, 0.19), (-0.1546, 0.1456), (0.15, 0.50))

def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)

GRAIN = """<?xml version="1.0" ?>
<sdf version="1.9"><model name="{name}"><pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.3f}</pose>
<link name="link"><inertial><mass>{m:.5f}</mass><inertia><ixx>{i:.9f}</ixx><ixy>0</ixy><ixz>0</ixz>
<iyy>{i:.9f}</iyy><iyz>0</iyz><izz>{i:.9f}</izz></inertia></inertial>
<collision name="collision"><geometry><box><size>{s} {s} {s}</size></box></geometry>
<surface><friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction>
<bounce><restitution_coefficient>0</restitution_coefficient></bounce></surface></collision>
<visual name="visual"><geometry><box><size>{s} {s} {s}</size></box></geometry>
<material><ambient>0.78 0.68 0.49 1</ambient><diffuse>0.84 0.74 0.54 1</diffuse></material></visual>
</link></model></sdf>
"""


def cad_to_fp(p):
    """bot_arm's base_link (Fusion CAD frame) -> base_footprint (x forward)."""
    return (p[1], -p[0], p[2] + BASE_H)


def quat_rot(q, v):
    x, y, z, w = q
    # v' = q v q*
    ux, uy, uz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * ux + (y * uz - z * uy), v[1] + w * uy + (z * ux - x * uz),
            v[2] + w * uz + (x * uy - y * ux))


def world_poses(world):
    """name -> ((x, y, z), (qx, qy, qz, qw)) of every model, from gz."""
    out = subprocess.run(['gz', 'topic', '-e', '-n', '1', '-t', f'/world/{world}/pose/info'],
                         capture_output=True, text=True, timeout=20).stdout
    poses = {}
    for blk in re.split(r'\npose \{', out):
        n = re.search(r'name: "([^"]+)"', blk)
        if not n:
            continue
        def val(sect, k, d=0.0):
            m = re.search(sect + r' \{([^}]*)\}', blk)
            if not m:
                return d
            mm = re.search(k + r': ([-\d.e+]+)', m.group(1))
            return float(mm.group(1)) if mm else d
        poses[n.group(1)] = ((val('position', 'x'), val('position', 'y'), val('position', 'z')),
                             (val('orientation', 'x'), val('orientation', 'y'),
                              val('orientation', 'z'), val('orientation', 'w', 1.0)))
    return poses


class Demo(Node):
    def __init__(self, a):
        super().__init__('servo_dig_demo')
        self.a = a
        self.pose_pub = self.create_publisher(String, '/arm/pose', 10)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.gate = self.create_publisher(Float64, '/hopper/gate_cmd', 10)
        self.status = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/arm/status', self.on_status, qos)
        self.poses = servo_lib.load_config()['poses']
        share = get_package_share_directory('bot_arm')
        self.model = arm_model.ArmModel(os.path.join(share, 'urdf', 'bot.urdf'),
                                        os.path.join(share, 'meshes'))
        self.gate_opened = False
    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, sec):
        end = self.now() + sec
        while self.now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def go(self, name, timeout=40.0):
        want = {k: float(v) for k, v in self.poses[name].items()}
        t0 = self.now()
        sent = -1e9
        while self.now() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            st = self.status or {}
            tgt = st.get('target', {})
            if self.now() - sent > 1.0 and \
               not all(abs(tgt.get(k, 1e9) - v) < 0.5 for k, v in want.items()):
                self.pose_pub.publish(String(data=name))   # resend until accepted
                sent = self.now()
            if f'pose {name}:' in st.get('error', '') and sent > t0 - 1e8:
                raise RuntimeError(st['error'])          # the driver refused this move
            tgt, meas = st.get('target', {}), st.get('measured', {})
            if all(abs(tgt.get(k, 1e9) - v) < 0.5 for k, v in want.items()) and \
               all(abs(meas.get(k, 1e9) - v) < 4.0 for k, v in want.items()):
                self.sleep(0.5)
                err = {k[4:]: round(meas[k] - v, 1) for k, v in want.items()}
                self.get_logger().info(f'{name:6s} reached in {self.now() - t0:4.1f} s, '
                                       f'error deg {err}')
                return
        st = self.status or {}
        self.get_logger().warn(f'{name}: not reached in {timeout:g} s; measured '
                               f'{st.get("measured")} target {st.get("target")}')

    def drive(self, dist, speed):
        t = Twist()
        t.linear.x = math.copysign(abs(speed), dist)
        end = self.now() + abs(dist / speed)
        while self.now() < end:
            self.cmd.publish(t)
            self.sleep(0.05)
        self.cmd.publish(Twist())
        self.sleep(1.0)

    # ------------------------------------------------------------ grains
    def rover(self):
        p = world_poses(self.a.world).get('cac_rover')
        if p is None:
            raise RuntimeError('cac_rover not in /pose/info')
        return p

    def to_world(self, rover, fp):
        (rx, ry, rz), q = rover
        v = quat_rot(q, fp)
        return rx + v[0], ry + v[1], rz + v[2]

    def to_fp(self, rover, w):
        (rx, ry, rz), (x, y, z, qw) = rover
        return quat_rot((-x, -y, -z, qw), (w[0] - rx, w[1] - ry, w[2] - rz))

    def remove_grains(self):
        old = [n for n in world_poses(self.a.world) if n.startswith('grain_')]
        for n in old:
            subprocess.run(['gz', 'service', '-s', f'/world/{self.a.world}/remove',
                            '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
                            '--timeout', '3000', '--req', f'name: "{n}" type: MODEL'],
                           capture_output=True, text=True)
        if old:
            self.get_logger().info(f'removed {len(old)} old grains')

    def spawn_bed(self):
        self.remove_grains()
        q = {k: math.radians(float(v)) for k, v in self.poses['dig'].items()}
        Ts = self.model.fk(q)
        pts = [cad_to_fp(p) for p in self.model._transform(Ts['collector_1'], self.model.arm_pts['collector_1'])]
        teeth_x = max(p[0] for p in pts)
        ys = sorted(p[1] for p in pts)
        yc, half = (ys[0] + ys[-1]) / 2, (ys[-1] - ys[0]) / 2 - 0.02
        s = self.a.size
        rover = self.rover()
        yaw = 2 * math.atan2(rover[1][2], rover[1][3])
        cols = max(1, int(2 * half / (s * 1.15)))
        tmp = tempfile.mkdtemp(prefix='servo_grains_')
        n = 0
        for layer in range(self.a.layers):
            for r in range(self.a.rows):
                for c in range(cols):
                    fx = teeth_x + self.a.gap + s / 2 + r * s * 1.1
                    fy = yc - half + s / 2 + c * (2 * half - s) / max(1, cols - 1)
                    fz = s / 2 + 0.004 + layer * s * 1.05
                    wx, wy, wz = self.to_world(rover, (fx, fy, fz))
                    name = f'grain_{n}'
                    path = os.path.join(tmp, name + '.sdf')
                    m = s ** 3 * 1600.0
                    open(path, 'w').write(GRAIN.format(name=name, x=wx, y=wy, z=wz, yaw=yaw, s=s,
                                                       m=m, i=m * s * s / 6))
                    subprocess.run(['gz', 'service', '-s', f'/world/{self.a.world}/create',
                                    '--reqtype', 'gz.msgs.EntityFactory', '--reptype', 'gz.msgs.Boolean',
                                    '--timeout', '5000', '--req', f'sdf_filename: "{path}"'],
                                   capture_output=True, text=True)
                    n += 1
        self.get_logger().info(f'spawned {n} grains ({s * 1000:.0f} mm, {self.a.rows} x {cols} x '
                               f'{self.a.layers}) from {teeth_x + self.a.gap:.2f} m ahead of base_footprint')
        self.sleep(2.0)
        return n

    def census(self, label):
        poses = world_poses(self.a.world)
        rover = poses['cac_rover']
        cnt = {'hopper': 0, 'raised': 0, 'ground': 0, 'unloaded': 0}
        for name, (p, _) in poses.items():
            if not name.startswith('grain_'):
                continue
            f = self.to_fp(rover, p)
            if all(lo <= v <= hi for v, (lo, hi) in zip(f, HOPPER)):
                cnt['hopper'] += 1
            elif self.gate_opened and 0.19 < f[0] < 0.60 and abs(f[1]) < 0.30 and f[2] < 0.10:
                cnt['unloaded'] += 1   # out through the gate, on the ground in front
            elif f[2] > 0.10:
                cnt['raised'] += 1     # lifted off the ground: in the collector
            else:
                cnt['ground'] += 1
        self.get_logger().info(f'[{label}] in hopper {cnt["hopper"]}, in collector/raised '
                               f'{cnt["raised"]}, on the ground {cnt["ground"]}'
                               + (f' (of which out through the gate {cnt["unloaded"]})'
                                  if self.gate_opened else ''))
        return cnt

    def run(self):
        t0 = time.time()
        # sim clock, the driver's status and both subscribers must be there
        # first: messages published before discovery matches are simply lost
        while (self.status is None or len(self.status.get('measured', {})) < 4 or self.now() <= 0
               or not self.pose_pub.get_subscription_count() or not self.cmd.get_subscription_count()):
            rclpy.spin_once(self, timeout_sec=0.2)
            if time.time() - t0 > 60:
                raise RuntimeError('no /arm/status with measured angles, /clock or subscribers: is '
                                   'servo_driver (bot_arm arm.launch.py sim:=true) running?')
        self.go('stow')
        if not self.a.no_spawn:
            self.spawn_bed()
        total = {}
        unloaded = None
        # Leaving stow straight for carry/dig is refused by the driver (the wrist
        # swings through the arm, or the teeth through the ground): go out over
        # the hopper first. Every leg below was path-checked with bot_arm's model.
        self.go('lift')
        for c in range(self.a.cycles):
            self.get_logger().info(f'--- cycle {c + 1}')
            self.go('carry')
            self.go('dig')
            self.drive(self.a.push, 0.08)
            self.go('curl')                  # wrist up in place: the floor comes up under the load
            self.go('raise')
            self.sleep(1.0)
            self.census(f'cycle {c + 1} after curl')
            self.go('carry')
            self.census(f'cycle {c + 1} carried')
            self.go('lift')
            self.go('pour')
            self.sleep(2.0)
            self.go('lift')
            total = self.census(f'cycle {c + 1} after pour')
            self.drive(-self.a.push, 0.05)
        if self.a.unload and total.get('hopper'):
            # The front gate slides up 0.13 m and the load runs down the 35 deg
            # hopper floor and out of the front. Arm stays up over the box.
            # Grains ahead of the box were left by the dig, so count after minus before.
            self.gate_opened = True
            before = self.census('before unloading')
            self.get_logger().info('unload: front gate open')
            for _ in range(20):
                self.gate.publish(Float64(data=0.13))
                self.sleep(0.25)
            self.sleep(6.0)
            after = self.census('gate open 6 s')
            unloaded = before['hopper'] - after['hopper']
            self.get_logger().info(f'unload: {unloaded} of {before["hopper"]} grains left the hopper')
            for _ in range(8):
                self.gate.publish(Float64(data=0.0))
                self.sleep(0.25)
        self.go('stow')
        self.get_logger().info(f'DONE: {self.a.cycles} cycle(s), {total.get("hopper", 0)} grains poured into '
                               f'the hopper' + ('' if unloaded is None else
                                                f', {unloaded} unloaded through the gate'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    ap.add_argument('--cycles', type=int, default=1)
    ap.add_argument('--size', type=float, default=0.03, help='grain edge, m')
    ap.add_argument('--rows', type=int, default=3, help='grain rows, front to back')
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--gap', type=float, default=0.10, help='teeth to the first row, m')
    ap.add_argument('--push', type=float, default=0.20, help='drive into the bed, m')
    ap.add_argument('--no-unload', dest='unload', action='store_false',
                    help='skip opening the front gate at the end')
    ap.add_argument('--no-spawn', action='store_true')
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = Demo(a)
    node.set_parameters([Parameter('use_sim_time', value=True)])
    try:
        node.run()
    except (KeyboardInterrupt, RuntimeError) as e:
        node.get_logger().error(str(e))
    finally:
        node.cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
