#!/usr/bin/env python3
"""
Dig-and-dump cycle for the 1-DOF over-the-top loader (bucket fixed to the arm).

    ros2 launch cac_sim sim.launch.py x:=-3.6 y:=-0.1 yaw:=0 route_markers:=false
    python3 scripts/spawn_cubes.py
    python3 scripts/loader_mission.py --passes 3

    # the team CAD: sim.launch.py ... model:=cac_bot, then
    python3 scripts/spawn_cubes.py --cols 7
    python3 scripts/loader_mission.py --model cac_bot --passes 3

One pass:
  1. go to an approach point in front of the pile, on this pass's LANE (a strip
     of the pile one bucket wide), arm in the carry pose
  2. lower the arm to the dig pose: arm level, so the fixed bucket is level
     with its floor a few mm under grade
  3. drive straight in; the floor slides UNDER the cubes (it does not collide
     with the terrain, see the loader section of rover.urdf.xacro) until the
     back wall reaches the near face of the pile, or the rover stalls
  4. lift to the carry angle, which also tips the lip up, and reverse out
  5. swing the arm up past vertical; the bucket turns with it and pours,
     mouth down, onto the sloped hopper floor in the top of the frame
  6. bring the arm back and move to the NEXT lane, so each pass takes a fresh
     part of the pile

With --keep-load the cubes stay physical, and at the end the rear gate opens
and the load runs off the low end of the floor behind the rover: the berm
placement. Without it, delivered cubes are counted and then removed (see
absorb()), and there is nothing to unload.

EVALUATION HARNESS, NOT AUTONOMY: it servos on /ground_truth/pose. The marker
route (marker_mission.py) is what drives the rover without ground truth; this
script exists to develop and measure the loader itself.
"""

import argparse
import json
import math
import subprocess
import threading
import time

import rclpy
import rclpy.executors
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage

# Geometry, kept in step with the loader section of urdf/rover.urdf.xacro.
LIFT_X = 0.55        # lift pivot ahead of base_footprint (front posts), m
LIFT_H = 0.22        # lift pivot above base_footprint (0.16 - 0.06 + 0.12), m
ARM_LEN = 0.72
BKT_L = 0.38         # floor length
BKT_H = 0.22         # pivot to floor top
BKT_MOUNT = 0.0      # bucket floor pitch relative to the arm (bkt_mount); world pitch = q + this
# Hopper, rover (base_footprint) frame: the upper triangle of the frame side,
# above the floor diagonal from (FRAME_X, TOP) down to (-FRAME_X, BOTTOM), and
# below the rim. Inner half-width is the frame's 0.30 less the side panel.
FRAME_X = 0.55
HOP_BOTTOM, HOP_TOP, HOP_RIM = 0.10, 0.60, 0.68
HOP_HALF_W = 0.294

# Lift angles. The bucket is welded to the arm, so each one is also a bucket
# pitch (q + BKT_MOUNT); see the loader section of the URDF.
CARRY_Q = -0.35      # while driving: bucket clear of the ground, lip 0.13 m above the heel
TRAVEL_Q = -1.45     # arm folded up, bucket just ahead of the front posts: shortest rover
DUMP_Q = -2.25       # past vertical: mouth down over the middle of the hopper
SHAKE = 0.20         # dump shake amplitude, rad, further over (lift limit is -2.50)
GATE_OPEN = 1.40     # rear gate, rad
# Where this chassis actually pivots, m ahead of base_footprint. Measured
# 2026-10-16 from ground truth, arcs at v 0.15 / w +-0.6: +0.31 with the arm
# forward, +0.29 upright, i.e. near the front axle (+0.36), not the origin. A
# right turn therefore throws base_footprint LEFT at nearly the forward speed,
# and steering by base_footprint is positive feedback. goto() and straight()
# steer this point instead, which moves like a unicycle.
PIVOT_X = 0.30
# The hopper floor as a line in the rover frame, (x, z) at each end, and the
# frame's footprint for on_rover(). The stand-in's floor rises to the FRONT.
HOP_X0, HOP_Z0, HOP_X1, HOP_Z1 = -FRAME_X, HOP_BOTTOM, FRAME_X, HOP_TOP
BODY_REAR, BODY_FRONT, BODY_HALF_W = -FRAME_X, FRAME_X, 0.35
GATE_FRONT = False   # the stand-in's gate is the rear wall
LANES = [0.0, -0.53, 0.53]
FLOOR_DEPTH = 0.012
# How the dump shakes: out to DUMP_Q - SHAKE and back. A negative SHAKE swings
# back toward vertical instead, for an arm whose dump pose is at its limit.

# ---------------------------------------------------------------- cac_bot
# urdf/cac_bot.urdf.xacro, the team's CAD. Everything below is in the rover
# (base_footprint) frame, from that file. The bucket is a small dustpan WELDED
# to the arm: its points are given relative to the lift pivot at q = 0, and
# turn with q about +y (negative lifts).
CAC_BOT = dict(
    LIFT_X=0.2157, LIFT_H=0.19,
    # Heel (where the floor meets the back wall, which is what stops a cube)
    # and the tooth tip, relative to the pivot at q = 0. Floor + lip 0.137 m
    # long, 0.29 m wide, back wall ~0.14 m high: ONE row of 0.10 m cubes.
    HEEL=(0.270, -0.183), TIP=(0.407, -0.205),
    CARRY_Q=-0.45,       # lip 15 deg UP (the floor is 5 deg lip-down at q 0), tip 0.17 m up
    TRAVEL_Q=-1.45,      # bucket over the front lugs, clear of the gate's stream
    DUMP_Q=-2.40,        # the joint limit (-2.4086): mouth down over the front lip
    SHAKE=-0.30,         # so shake BACK toward vertical and return to the stop
    GATE_OPEN=0.25,      # prismatic, m: past any stroke, so the slider runs to its limit (gate_stroke)
    PIVOT_X=0.035,       # measured 2026-10-23; see pivot_x in the URDF
    # Hopper floor: 35 deg, DOWN to the front, from the rear block to the gate.
    HOP_X0=-0.113, HOP_Z0=0.390, HOP_X1=0.190, HOP_Z1=0.172,
    HOP_RIM=0.39, HOP_HALF_W=0.15,
    BODY_REAR=-0.205, BODY_FRONT=0.236, BODY_HALF_W=0.26,
    FRAME_X=0.236,       # used by callers as "front/rear edge of the frame"
    GATE_FRONT=True,
    # Centred BETWEEN two cube columns (spawn_cubes pitch 0.106), so two whole
    # cubes fit the 0.29 m bucket; a lane on a column takes one and splits the
    # neighbours on the side walls (bench 2026-10-24: 1 cube vs 2).
    LANES=[0.053, -0.159, 0.265],
    # The joint stops at 0, where the tip is already 15 mm under grade, so
    # the dig depth is that and not deeper.
    FLOOR_DEPTH=0.012,
)
# cac_bot with gate_side:=rear (a what-if, not the team's design): the
# floor turned round, 29 deg DOWN to the back, from the top of the front wall
# to the rear wall, and the slider in the rear wall. Everything else as above.
CAC_BOT_REAR = dict(
    HOP_X0=-0.198, HOP_Z0=0.174, HOP_X1=0.190, HOP_Z1=0.390,
    BODY_REAR=-0.211,    # the gate plate
    GATE_FRONT=False,
)
MODEL = 'rover'


def use_model(name, gate='front'):
    """Swap this module's geometry for urdf/<name>.urdf.xacro. Call it before
    anything reads the constants; competition_mission.py does, via --model.
    gate is cac_bot's gate_side (sim.launch.py gate_side:=), rear or front."""
    global MODEL
    if name == 'cac_bot':
        globals().update(CAC_BOT)
        if gate == 'rear':
            globals().update(CAC_BOT_REAR)
        elif gate != 'front':
            raise ValueError(f'unknown gate side {gate!r}')
    elif name != 'rover':
        raise ValueError(f'unknown model {name!r}')
    MODEL = name


def _turn(p, q):
    """A point (x, z) relative to the lift pivot, turned by lift angle q."""
    x, z = p
    return x * math.cos(q) + z * math.sin(q), -x * math.sin(q) + z * math.cos(q)


def dig_geometry(floor_depth):
    """(q_dig, reach): the lift angle that runs the bucket floor floor_depth
    under grade, and how far ahead of base_footprint the back wall then is
    (what meets the pile's near face). With BKT_L the lip is at reach + BKT_L."""
    if MODEL == 'cac_bot':
        # tip height above ground = LIFT_H + z_tip(q) = -floor_depth, with
        # z_tip(q) = -x sin q + z cos q = R cos(q + phi). The joint stops at 0.
        x, z = TIP
        R, phi = math.hypot(x, z), math.atan2(x, z)
        c = clamp(-(LIFT_H + floor_depth) / R, -1.0, 1.0)
        q = min(0.0, math.acos(c) - phi)
        return q, LIFT_X + _turn(HEEL, q)[0]
    q = math.asin((LIFT_H - (BKT_H - floor_depth)) / ARM_LEN)
    return q, LIFT_X + ARM_LEN * math.cos(q)


def bucket_length():
    """Back wall to lip along the floor, m: BKT_L, measured for this model."""
    return TIP[0] - HEEL[0] if MODEL == 'cac_bot' else BKT_L


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Loader(Node):
    def __init__(self, sim_time=True):
        super().__init__('loader_mission')
        # the sim runs on /clock; the real rover (autonomous_mission.py --real) on the wall clock
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=sim_time)])
        self.pose = None
        self.joints = {}
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/arm/lift_cmd', 10)
        self.gate_pub = self.create_publisher(Float64, '/hopper/gate_cmd', 10)
        self.gate = 0.0                     # rear gate setpoint, rad; 0 is shut
        self.create_subscription(TFMessage, '/ground_truth/pose', self.on_gt, 10)
        self.create_subscription(JointState, '/joint_states', self.on_js, 10)
        # Lift setpoint, re-sent at 20 Hz. Start from the STOWED rest pose the
        # URDF's controller holds at spawn, so the first arm_to() ramps out of it
        # instead of stepping 1.1 rad the moment this node starts publishing.
        self.q = TRAVEL_Q
        self.create_timer(0.05, self.send_arm)

    # ---------------------------------------------------------------- io
    def on_gt(self, msg):
        for tr in msg.transforms:
            if tr.child_frame_id == 'cac_rover':
                t = tr.transform.translation
                self.pose = (t.x, t.y, yaw_of(tr.transform.rotation))

    def on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.joints[n] = p

    def send_arm(self):
        self.lift_pub.publish(Float64(data=self.q))
        self.gate_pub.publish(Float64(data=self.gate))

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sleep(self, sim_s):
        end = self.now() + sim_s
        while self.now() < end:
            time.sleep(0.01)

    def drive(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd.publish(m)

    def stop(self, settle=0.6):
        for _ in range(5):
            self.drive(0, 0)
            time.sleep(0.02)
        self.sleep(settle)

    # ---------------------------------------------------------------- arm
    def arm_to(self, q, secs):
        """Ramp the lift to q. The bucket follows: its world pitch is q + BKT_MOUNT."""
        q0 = self.q
        t0 = self.now()
        while True:
            s = clamp((self.now() - t0) / secs, 0.0, 1.0)
            s = s * s * (3 - 2 * s)          # smoothstep: no jerk at either end
            self.q = q0 + (q - q0) * s
            if s >= 1.0:
                break
            time.sleep(0.02)
        self.sleep(0.4)

    def dump(self):
        """Over the top, pour, shake, and back to the carry angle."""
        self.arm_to(DUMP_Q, 6.0)
        for _ in range(2):
            self.arm_to(DUMP_Q - SHAKE, 0.4)
            self.arm_to(DUMP_Q, 0.4)
        self.sleep(1.0)
        self.arm_to(CARRY_Q, 5.0)

    def agitate(self, reps=2, w=0.8, jerk_v=0.25, toward=1):
        """Shake the load toward an open gate: yaw wiggles knock cubes off the
        jambs sideways, and a short reverse jerk (stopping from it throws the
        load FORWARD) feeds the next one into the opening. Net zero motion, give
        or take the chassis's turn drift. For cac_bot's front gate, which a
        cube on its 35 deg floor only just fits (see its gate section).
        toward=-1 mirrors the jerk for a rear gate."""
        for _ in range(reps):
            for wz, t in ((w, 0.25), (-w, 0.5), (w, 0.25)):
                end = self.now() + t
                while self.now() < end:
                    self.drive(0, wz)
                    time.sleep(0.02)
            for v in (-toward * jerk_v, toward * jerk_v):
                end = self.now() + 0.25
                while self.now() < end:
                    self.drive(v, 0)
                    time.sleep(0.02)
                self.stop(0.2)
        self.stop(0.4)

    def joint_err(self):
        return self.joints.get('loader_lift_joint', float('nan')) - self.q

    # ---------------------------------------------------------------- base
    def pivot(self):
        """Pose of the chassis pivot point; see PIVOT_X."""
        px, py, th = self.pose
        return px + PIVOT_X * math.cos(th), py + PIVOT_X * math.sin(th), th

    def goto(self, x, y, tol=0.06, vmax=0.25, timeout=60, heading=0.0):
        """Pure-pursuit to a point, FORWARD or in REVERSE, whichever faces it.

        Forward-only used to meet a target behind the rover by turning round
        on the spot, and turn-in-place is this chassis's worst primitive:
        measured 2026-10-16, a 0.21 m step back from the spawn became a 180 deg
        spin that slid the rover 1.0 m in x and 1.2 m in y and wedged it, and
        the run before drove off the arena edge the same way. The lane change
        between passes asks for the same kind of move. Committing to a
        direction once, at the start, keeps it from dithering at 90 deg."""
        # Steer the pivot point to where it will be when base_footprint is at
        # (x, y) facing `heading`.
        gx, gy = x + PIVOT_X * math.cos(heading), y + PIVOT_X * math.sin(heading)
        px, py, th = self.pivot()
        sgn = 1 if abs(wrap(math.atan2(gy - py, gx - px) - th)) <= math.pi / 2 else -1
        t0 = self.now()
        while self.now() - t0 < timeout:
            px, py, th = self.pivot()
            dx, dy = gx - px, gy - py
            d = math.hypot(dx, dy)
            if d < tol:
                break
            # heading error of the end that leads: the nose, or the tail in reverse
            err = wrap(math.atan2(dy, dx) - th - (0 if sgn > 0 else math.pi))
            # Close by, but only reachable by pivoting (passed it, or it is
            # nearly abeam): stop. Pivoting is the very move this function
            # avoids; measured 2026-10-16, an arc that missed by 0.16 m orbited
            # and wedged at -156 deg, and a target 0.13 m abeam set off a spin
            # that dug the next pass 0.23 m off its lane. The caller's straight,
            # lane-holding run-in takes out what is left.
            if d < 0.3 and abs(err) > 1.2:
                break
            if abs(err) > 1.2:
                self.drive(0, clamp(1.5 * err, -0.9, 0.9))
            else:
                v = clamp(vmax * math.cos(err), 0.06, vmax) * min(1, d / 0.3 + 0.3)
                self.drive(sgn * v, clamp(2.0 * err, -0.8, 0.8))
            time.sleep(0.02)
        self.stop()

    def align(self, yaw, tol=0.03, timeout=25):
        t0 = self.now()
        while self.now() - t0 < timeout:
            err = wrap(yaw - self.pose[2])
            if abs(err) < tol:
                break
            self.drive(0, clamp(2.0 * err, -0.7, 0.7) + math.copysign(0.12, err))
            time.sleep(0.02)
        self.stop()

    def straight(self, v, lane_y, until, timeout=30, stall=None, heading=0.0):
        """Drive along +x holding y = lane_y and yaw 0 until until(pose) is true.
        With stall=(seconds, metres), also stop if the rover moved less than that
        over the window, which is what pushing into a heavy pile looks like.
        heading=pi holds the same lane facing -x instead (cac_bot faces the berm
        to unload through its front gate)."""
        ch = math.cos(heading)
        t0 = self.now()
        hist = []
        why = 'timeout'
        while self.now() - t0 < timeout:
            px, py, th = self.pose
            if until(self.pose):
                why = 'reached'
                break
            hist.append((self.now(), px))
            if stall and hist[-1][0] - hist[0][0] > stall[0]:
                while hist[-1][0] - hist[0][0] > stall[0]:
                    hist.pop(0)
                if abs(px - hist[0][1]) < stall[1]:
                    why = 'stalled'
                    break
            sgn = 1 if v > 0 else -1
            # lane error measured at the pivot point, not base_footprint: see PIVOT_X
            cy = py + PIVOT_X * math.sin(th)
            w = clamp(sgn * (-2.0 * (cy - lane_y) * ch) - 2.5 * wrap(th - heading), -0.6, 0.6)
            self.drive(v, w)
            time.sleep(0.02)
        self.stop()
        return why


def read_world(world='cac_arena'):
    """(rover (x,y,z,yaw), {cube: (x,y,z)}) from pose/info, which lists entities
    at rest too (dynamic_pose/info does not, and resting cubes are the point)."""
    out = subprocess.run(['gz', 'topic', '-e', '-t', f'/world/{world}/pose/info',
                          '-n', '1', '--json-output'],
                         capture_output=True, text=True, timeout=20).stdout
    rover, cubes = None, {}
    for line in out.splitlines():
        if not line.strip().startswith('{'):
            continue
        for e in json.loads(line).get('pose', []):
            p, q = e.get('position', {}), e.get('orientation', {})
            xyz = (p.get('x', 0.0), p.get('y', 0.0), p.get('z', 0.0))
            if e.get('name') == 'cac_rover':
                qw, qx, qy, qz = (q.get(k, 0.0) for k in ('w', 'x', 'y', 'z'))
                rover = xyz + (math.atan2(2 * (qw * qz + qx * qy),
                                          1 - 2 * (qy * qy + qz * qz)),)
            elif e.get('name', '').startswith('cube_'):
                cubes[e['name']] = xyz
    return rover, cubes


def rover_frame(rover, c):
    dx, dy = c[0] - rover[0], c[1] - rover[1]
    cy, sy = math.cos(rover[3]), math.sin(rover[3])
    return cy * dx + sy * dy, -sy * dx + cy * dy, c[2] - rover[2]


def in_bucket(rover, c, q):
    """cac_bot: is cube centre c inside the welded bucket with the lift at q?
    The cube goes into the arm frame (pivot at LIFT_X, LIFT_H; turned back by
    q) and is tested against the box from the heel to the tip, floor to just
    over the back wall's 0.14 m."""
    lx, ly, lz = rover_frame(rover, c)
    ax, az = _turn((lx - LIFT_X, lz - LIFT_H), -q)
    return (HEEL[0] - 0.03 < ax < TIP[0] + 0.02 and abs(ly) < 0.16
            and HEEL[1] - 0.01 < az < HEEL[1] + 0.17)


def hopper_floor(lx):
    return HOP_Z0 + (lx - HOP_X0) * (HOP_Z1 - HOP_Z0) / (HOP_X1 - HOP_X0)


def in_hopper(rover, c):
    lx, ly, lz = rover_frame(rover, c)
    return (HOP_X0 < lx < HOP_X1 and abs(ly) < HOP_HALF_W
            and hopper_floor(lx) < lz < HOP_RIM + 0.10)


def on_rover(rover, c):
    """Resting anywhere on the rover's top or rim, hopper included."""
    lx, ly, lz = rover_frame(rover, c)
    return (BODY_REAR - 0.05 < lx < BODY_FRONT + 0.05 and abs(ly) < BODY_HALF_W
            and hopper_floor(lx) - 0.02 < lz < 1.0)


def absorb(names, world='cac_arena'):
    """Remove delivered cubes from the simulation. Every cube resting on the
    rover joins one constraint group with the rover's skeleton, and DART builds
    that group's LCP explicitly, so step cost grows with the SQUARE of the
    contact count (measured: 50 cubes aboard ran at RTF 0.04, the same 50 on the
    static pad at 0.6). Once counted, they are only a number."""
    for n in names:
        subprocess.run(['gz', 'service', '-s', f'/world/{world}/remove',
                        '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
                        '--timeout', '3000', '--req', f'name: "{n}" type: MODEL'],
                       capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pile', nargs=2, type=float, default=[-1.1, -0.1],
                    help='pile centre, world m; keep spawn_cubes.py --at in step')
    ap.add_argument('--pile-depth', type=float, default=0.32,
                    help='x extent of the pile, m (3 rows of 10 cm)')
    ap.add_argument('--cube', type=float, default=0.10, help='cube edge, m')
    ap.add_argument('--keep-load', action='store_true',
                    help='leave delivered cubes in the hopper as physical bodies '
                         'instead of removing them once counted, and open the rear '
                         'gate at the end to unload them. Honest and SLOW: RTF '
                         'falls to ~0.05 with a few dozen aboard.')
    ap.add_argument('--model', default='rover', choices=['rover', 'cac_bot'],
                    help='which urdf/<model>.urdf.xacro is in the sim (sim.launch.py model:=)')
    ap.add_argument('--gate', default='front', choices=['front', 'rear'],
                    help="cac_bot only: its gate_side in the sim (sim.launch.py gate_side:=)")
    ap.add_argument('--lanes', nargs='+', type=float, default=None,
                    help='y offsets from the pile centre, one per pass, cycled '
                         '(default: one bucket width apart for the model)')
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--floor-depth', type=float, default=None,
                    help='how far below grade the bucket floor runs, m')
    ap.add_argument('--push', type=float, default=0.03,
                    help='how far past the near face the back wall goes, m')
    args = ap.parse_args()
    use_model(args.model, args.gate)
    if args.lanes is None:
        args.lanes = LANES
    if args.floor_depth is None:
        args.floor_depth = FLOOR_DEPTH

    rclpy.init()
    node = Loader()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    log = node.get_logger().info
    while node.pose is None:
        time.sleep(0.1)

    # Dig pose: pivot BKT_H - floor_depth above the ground. The bucket then
    # pitches by q_dig + BKT_MOUNT, ~1 deg lip down at the default depth.
    q_dig, reach = dig_geometry(args.floor_depth)
    x_near = args.pile[0] - args.pile_depth / 2
    # Lip 0.15 m short of the pile, and line up 0.15 m behind that. Both were
    # 0.25 / 0.30 with the old 0.89 m reach; at 1.27 m the old margins put the
    # rover's tail through the arena's west wall at the default pile.
    x_app = x_near - 0.15 - reach - bucket_length()
    log(f'model {MODEL}: q_dig {q_dig:.3f}, back wall reach {reach:.3f}, approach x {x_app:.2f}')

    rover, cubes = read_world()
    log(f'{len(cubes)} cubes in the world, {sum(in_hopper(rover, c) for c in cubes.values())} in the hopper')

    node.arm_to(CARRY_Q, 2.0)
    results = []
    delivered = 0
    for k in range(args.passes):
        lane = args.pile[1] + args.lanes[k % len(args.lanes)]
        log(f'--- pass {k + 1}: lane y = {lane:+.2f}')
        # LANE CHANGE. From where the last pass left off the new lane is nearly
        # abeam, and goto meets that with turn-in-place, which on this chassis
        # slides 1+ m (measured 2026-10-16; the cause of the 2026-10-08 "pass 2
        # turns the wrong way and runs off"). A tight reverse S-curve between
        # the pile and the west wall overshot as well: there is ~0.5 m of x.
        # Folding the arm upright buys ~1 m more, because the bucket then sits
        # over the frame instead of 1.6 m ahead. So: fold, back straight out,
        # one gentle forward arc to a point well ahead on the new lane, then
        # straight back down the lane (lane-holding on) to the run-in start.
        if abs(node.pose[1] - lane) > 0.15:
            node.arm_to(TRAVEL_Q, 2.5)
            node.straight(-0.15, node.pose[1], lambda p: p[0] <= x_app - 0.7, timeout=20)
            node.goto(x_app + 0.5, lane, tol=0.15)
            node.align(0.0)
            node.straight(-0.15, lane, lambda p: p[0] <= x_app - 0.15, timeout=30)
            node.arm_to(CARRY_Q, 2.0)
        else:
            # Line up short of the pile; the straight run-in below holds the lane.
            node.goto(x_app - 0.15, lane, tol=0.10)
        node.align(0.0)
        node.straight(0.18, lane, lambda p: p[0] >= x_app)
        node.arm_to(q_dig, 2.5)
        log(f'dig pose, lift joint error {node.joint_err():+.3f}')
        why = node.straight(0.15, lane,
                            lambda p: p[0] + reach >= x_near + args.push,
                            stall=(1.5, 0.02))
        px = node.pose[0]
        log(f'push ended: {why}, back wall at {px + reach - x_near:+.3f} m past the near face')
        # Lift clear before moving: dragging a full bucket backwards along the
        # ground would leave the load behind. Lifting is also the curl.
        node.arm_to(CARRY_Q, 3.0)
        node.straight(-0.15, lane, lambda p: p[0] <= x_app - 0.2, timeout=15)
        rover, cubes = read_world()
        lifted = sum(1 for c in cubes.values()
                     if c[2] > rover[2] + 0.15 and not on_rover(rover, c))
        log(f'raised clear: {lifted} cubes up in the bucket')
        node.dump()
        node.sleep(1.0)
        rover, cubes = read_world()
        landed = [n for n, c in cubes.items() if in_hopper(rover, c)]
        n_deck = sum(on_rover(rover, c) and not in_hopper(rover, c)
                     for c in cubes.values())
        if args.keep_load:
            delivered = len(landed)
        else:
            absorb(landed)
            delivered += len(landed)
        results.append((lane, lifted, len(landed), delivered, n_deck))
        log(f'pass {k + 1} done: {len(landed)} landed in the hopper this pass, '
            f'{delivered} delivered in total, {n_deck} on the rover outside it')

    if args.keep_load:
        # Berm placement: open the gate, let the load run off the low end of
        # the floor, creep away from it so it is not trapped under the gate,
        # shut. The stand-in's gate is at the rear, cac_bot's at the front.
        if GATE_FRONT:
            node.arm_to(TRAVEL_Q, 2.5)     # bucket up out of the stream
        rover, cubes = read_world()
        aboard = {n for n, c in cubes.items() if in_hopper(rover, c)}
        node.gate = GATE_OPEN
        node.sleep(3.0)
        away = -0.10 if GATE_FRONT else 0.10
        node.straight(away, node.pose[1], lambda p: False, timeout=3)
        if MODEL == 'cac_bot':
            node.agitate(toward=1 if GATE_FRONT else -1)
        node.sleep(1.0)
        node.gate = 0.0
        node.sleep(1.5)
        rover, cubes = read_world()
        left = sum(in_hopper(rover, c) for c in cubes.values())
        side = 'in front of' if GATE_FRONT else 'behind'
        out = sum(1 for c in cubes.values()
                  if (BODY_FRONT < rover_frame(rover, c)[0] < 2.0 if GATE_FRONT
                      else -2.0 < rover_frame(rover, c)[0] < BODY_REAR)
                  and abs(rover_frame(rover, c)[1]) < 0.6
                  and not (GATE_FRONT and on_rover(rover, c)))
        if GATE_FRONT:
            # the pile is in front too, so count only what left the hopper
            out = sum(1 for n in aboard if not in_hopper(rover, cubes[n]))
        log(f'unload: {out} cubes on the ground {side} the rover, {left} still in the hopper')

    node.goto(x_app - 0.15, args.pile[1])
    log('summary  lane y | lifted | landed in hopper | delivered total | on deck')
    for r in results:
        log(f'         {r[0]:+.2f}  | {r[1]:6d} | {r[2]:16d} | {r[3]:15d} | {r[4]:7d}')
    # Stop the executor before tearing down, or the spin thread is still inside
    # it and the process aborts with "terminate called without an active
    # exception".
    executor.shutdown()
    spinner.join(timeout=2.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
