#!/usr/bin/env python3
"""
Full competition run on the rulebook replica: leave the starting zone, cross
the obstacle zone, dig in the excavation zone, carry the load to the berm
target and unload it there, and repeat. Two or more such cycles is what the
rulebook's Full Autonomy (600 pts) asks for. Scores the berm at the end the
way the judges do: volume inside the 1.5 x 0.9 m target, per minute, per kg.

    python3 scripts/gen_competition.py && colcon build --packages-select cac_sim
    ros2 launch cac_sim sim.launch.py world:=competition x:=-3.5 y:=-1.5 yaw:=0 route_markers:=false
    python3 scripts/spawn_cubes.py --at 3.2 -1.4 --cols 5 --rows 3 --benches 3 --yaw -1.5708 --pad 2.2 -1.4 3.4 1.6
    python3 scripts/competition_mission.py            # 2 cycles

THE LAYOUT IS CHOSEN SO THE WORK CYCLE IS ONE STRAIGHT LINE. The pile sits
in the excavation zone directly south of the berm target (both on arena
x 7.7). The rover digs FACING SOUTH, so its rear gate points at the berm, and
every cycle is: drive forward to the pile, dig, pour over the top into the
hopper, reverse straight north onto the target, open the gate. No turns.
Turning is this chassis's worst primitive (it pivots 0.30 m ahead of its
origin and slides), and it does all of it once, on the way in. The pile is
5 cubes across (one bucket width) and 9 deep, so each pass bites further
into the same lane instead of changing lanes; the near face is re-measured
before every pass.

Internally everything runs in a WORK FRAME rotated so the dig direction is
+x, which lets the loader primitives of loader_mission.py (lane-holding along
+x, the pivot-point steering) run unchanged.

EVALUATION HARNESS, NOT AUTONOMY: like loader_mission.py it servos on
/ground_truth/pose and reads the cube positions from Gazebo. The travel path
is a fixed list of waypoints for the schematic layout. Replacing those two
with RTAB-Map localisation and a planner on the LiDAR map is the next step.
"""

import argparse
import math
import os
import re
import subprocess
import threading
import time

import rclpy
import rclpy.executors

import arena_layout as A
import loader_mission as L
from loader_mission import clamp, wrap

DIG_HEADING = -math.pi / 2          # world yaw the rover digs along: south
CW, SW = math.cos(-DIG_HEADING), math.sin(-DIG_HEADING)
GRADE = 0.356                       # pad top, see spawn_cubes.py
# Unload: the gate drops the load ~0.2-0.5 m behind the frame's rear edge
# (-0.55 m), measured 2026-10-16 as "26-32 cubes behind the rover". So the
# rover stands with base_footprint ~0.75 m short of the berm centre. That
# put the first load mid-target; the stepped unload below drops close to the
# lip instead, so the first cycle now backs in deeper (rear edge 0.10 m past
# the centre) and later cycles fill the target north to south.
UNLOAD_BACK = 0.45
# The floor's low end is 0.10 m off the ground: exactly one cube. The first
# cube out lands under the lip and makes a flat step level with the floor, the
# next slides onto it and stops, and the rest queue behind (2026-10-17: 3, 5,
# then 9 left aboard with a fixed 3 s open + 0.3 m creep). So the unload creeps
# forward in steps WITH THE GATE OPEN, clearing room under the lip each time,
# until the hopper is empty or the drop line would leave the berm target.
UNLOAD_STEP = 0.08
UNLOAD_SPREAD = 0.25
# Later cycles must not back into the pile the earlier ones laid: reversing to
# a fixed spot shoved 8 cubes out past the target's far edge (2026-10-17), and
# pushing is bulldozing under the rules. The rear edge stops this far short of
# the pile's nearest cube centre, and never creeps past the target's near edge.
PILE_GAP = 0.12

# Travel route for the PIVOT point, arena frame, for the schematic layout:
# out of the start zone between markers 2 and 3, north of the crater at
# (3.97, 2.16) and the column, along y 3.35 through the gap to the boulder
# at (3.97, 4.60), into the construction zone, then a right-hand arc of
# radius 0.8 that ends on the dig lane facing south.
ARC_R = 0.8


def to_work(wx, wy):
    return CW * wx - SW * wy, SW * wx + CW * wy


def arena_to_work(x, y):
    return to_work(*A.to_world(x, y))


def work_to_arena(x, y):
    # inverse rotation, then arena offset
    wx, wy = CW * x + SW * y, -SW * x + CW * y
    return A.to_arena(wx, wy)


class CompetitionLoader(L.Loader):
    """The loader, seeing the world through the work frame."""

    def on_gt(self, msg):
        for tr in msg.transforms:
            if tr.child_frame_id == 'cac_rover':
                t = tr.transform.translation
                x, y = to_work(t.x, t.y)
                self.pose = (x, y, wrap(L.yaw_of(tr.transform.rotation) - DIG_HEADING))

    def follow(self, pts, v=0.20, look=0.45, wmax=0.8, tol=0.10, timeout=400):
        """Pure pursuit of the PIVOT point along a polyline (work frame).
        Rotates in place only if the path is more than ~70 deg off the nose,
        which with a sensible route happens only at the start.

        Speed is cut so the turn rate pure pursuit asks for never exceeds
        wmax. Clamping the turn rate at full speed instead (as before
        2026-10-20) let the rover run wide, then over-correct: the turn onto the
        dig lane swung to -124 deg against -90, and those swings are where the
        skid-steer wheels slide sideways -- all of the run's odometry error
        (0.3 -> 0.6 m) was built in them, none on the straights."""
        dense = [pts[0]]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.05))
            dense += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)]
        # Carry the last segment on past the end, for the look-ahead only.
        # Without it the target collapses onto the end point, the rover aims
        # at a POINT instead of along the lane, and alpha grows as it closes:
        # every run arrived 23-36 deg off heading. It stops when the pivot
        # passes the end ALONG the last segment, not when it is near it.
        (x0, y0), (ex, ey) = pts[-2], pts[-1]
        L_last = max(math.hypot(ex - x0, ey - y0), 1e-6)
        ux, uy = (ex - x0) / L_last, (ey - y0) / L_last
        n_real = len(dense)
        dense += [(ex + ux * 0.05 * k, ey + uy * 0.05 * k) for k in range(1, int(look / 0.05) + 3)]
        idx = 0
        t0 = self.now()
        while self.now() - t0 < timeout:
            px, py, th = self.pivot()
            win = range(idx, min(len(dense), idx + 40))
            idx = min(win, key=lambda i: math.hypot(dense[i][0] - px, dense[i][1] - py))
            if idx >= n_real - 3 and (px - ex) * ux + (py - ey) * uy > -tol:
                break
            j = idx
            while j < len(dense) - 1 and math.hypot(dense[j][0] - px, dense[j][1] - py) < look:
                j += 1
            tx, ty = dense[j]
            alpha = wrap(math.atan2(ty - py, tx - px) - th)
            if abs(alpha) > 1.2:
                self.drive(0, clamp(1.5 * alpha, -0.9, 0.9))
            else:
                ld = max(math.hypot(tx - px, ty - py), 0.15)
                k = 2 * math.sin(alpha) / ld                  # path curvature, 1/m
                vc = v * max(math.cos(alpha), 0.35)
                if abs(k) > 1e-6:
                    vc = min(vc, wmax / abs(k))
                vc = max(vc, 0.04)
                self.drive(vc, clamp(vc * k, -wmax, wmax))
            time.sleep(0.02)
        self.stop()


def read_world_work(world='cac_arena'):
    rover, cubes = L.read_world(world)
    if rover is not None:
        x, y = to_work(rover[0], rover[1])
        rover = (x, y, rover[2], wrap(rover[3] - DIG_HEADING))
    return rover, {n: to_work(c[0], c[1]) + (c[2],) for n, c in cubes.items()}


def near_face(cubes, rover, lane, half_w=0.22):
    """Work-x of the pile face nearest the rover, in this lane, among cubes
    still on the ground (not in or on the rover) IN THE EXCAVATION ZONE.

    The zone test is not optional: the berm is on the same lane, and once it
    holds cubes they are the "nearest face" in work-x. 2026-10-16, cycle 2 took
    the berm at arena y 4.71 for the pile, set its approach at y 6.51, and
    reversed the rover off the north edge of the arena."""
    xs = [c[0] for c in cubes.values()
          if abs(c[1] - lane) < half_w and c[2] < GRADE + 0.25
          and not L.on_rover(rover, c)
          and A.zone_of(*work_to_arena(c[0], c[1])) == 'excavation']
    return (min(xs) - 0.05) if xs else None


def berm_near_edge(rover, cubes, strip, half_w=0.40):
    """Work-x of the berm cube nearest the rover (largest work-x: the rover
    approaches from +x) IN THIS UNLOAD STRIP (work y = strip), or None while
    the strip is empty."""
    xs = [c[0] for c in cubes.values()
          if A.inside(A.BERM_TARGET, *work_to_arena(c[0], c[1]), margin=-0.4)
          and abs(c[1] - strip) < half_w and not L.on_rover(rover, c)]
    return max(xs) if xs else None


def unload(node, lane, x_limit):
    """Open the gate and creep forward in steps until the hopper is empty, the
    creep reaches UNLOAD_SPREAD, or the rear edge would pass x_limit (the
    target's near edge); shut the gate. Returns cubes still aboard."""
    node.gate = L.GATE_OPEN
    node.sleep(2.0)
    x0 = node.pose[0]
    while True:
        rover, cubes = read_world_work()
        left = sum(L.in_hopper(rover, c) for c in cubes.values())
        why = ('empty' if left == 0 else 'spread limit' if node.pose[0] - x0 >= UNLOAD_SPREAD
               else 'target edge' if node.pose[0] - L.FRAME_X + UNLOAD_STEP > x_limit else None)
        if why:
            break
        x_next = node.pose[0] + UNLOAD_STEP
        node.straight(0.08, lane, lambda p: p[0] >= x_next, timeout=5)
        node.sleep(1.0)
    node.gate = 0.0
    node.sleep(1.5)
    node.get_logger().info(f'unload stopped: {why}, crept {node.pose[0] - x0:.2f} m, {left} still aboard')
    return left


def berm_score(rover, cubes, cube):
    """Cubes resting inside the berm target, above grade, not on the rover."""
    n = 0
    for c in cubes.values():
        ax, ay = work_to_arena(c[0], c[1])
        if A.inside(A.BERM_TARGET, ax, ay) and c[2] > GRADE - 0.03 and not L.on_rover(rover, c):
            n += 1
    return n, n * (cube * 100) ** 3


def rover_mass():
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    urdf = subprocess.run(['xacro', os.path.join(pkg, 'urdf', 'rover.urdf.xacro')],
                          capture_output=True, text=True).stdout
    return sum(float(m) for m in re.findall(r'<mass value="([0-9.eE+-]+)"', urdf))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lane', type=float, default=A.BERM_CENTRE[0],
                    help='arena x of the dig lane; the pile and the berm sit on it')
    ap.add_argument('--cycles', type=int, default=2,
                    help='dig-carry-unload cycles; 2 is the team plan (and the rulebook minimum for Full Autonomy)')
    ap.add_argument('--cube', type=float, default=0.10)
    ap.add_argument('--push', type=float, default=0.03)
    ap.add_argument('--floor-depth', type=float, default=0.012)
    ap.add_argument('--travel-v', type=float, default=0.20, help='travel speed, m/s')
    ap.add_argument('--travel-look', type=float, default=0.45, help='pure pursuit look-ahead, m')
    ap.add_argument('--travel-wmax', type=float, default=0.8, help='travel turn-rate cap, rad/s')
    ap.add_argument('--arc-r', type=float, default=ARC_R, help='radius of the turn onto the lane, m')
    ap.add_argument('--run-in', type=float, default=0.5, help='straight track down the lane after the arc, m')
    ap.add_argument('--travel-only', action='store_true', help='stop after the travel (tuning runs)')
    ap.add_argument('--unload-strips', default='0,-0.45',
                    help="arena-x offset from the dig lane of each cycle's unload strip; the last one "
                         'repeats. One strip holds ~31 cubes (runs 9-13: 30-32; cycle 2 stopped at the '
                         'target edge with 11 aboard); the target is 1.5 m wide, the gate 0.6. West, '
                         'because east of the lane the rover would pass 2 cm from the boulder at (8.75, 2.45)')
    ap.add_argument('--skip-travel', action='store_true',
                    help='start from wherever the rover is, already on the lane')
    args = ap.parse_args()

    rclpy.init()
    node = CompetitionLoader()
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    log = node.get_logger().info
    while node.pose is None or node.now() == 0:
        time.sleep(0.1)
    mass = rover_mass()
    t_start = node.now()

    lane = arena_to_work(args.lane, 0.0)[1]          # work y of the lane
    x_unload = arena_to_work(args.lane, A.BERM_CENTRE[1] - UNLOAD_BACK)[0]
    # The rear edge may run 0.08 m PAST the target's near edge: cubes leave the
    # lip and land 0.13 m+ behind it (run 12: all 31 inside, nearest 0.18 m
    # in from the edge with the old -0.05 m margin).
    x_berm_near = arena_to_work(args.lane, A.BERM_TARGET[2])[0] + 0.08
    q_dig = math.asin((L.LIFT_H - (L.BKT_H - args.floor_depth)) / L.ARM_LEN)
    reach = L.LIFT_X + L.ARM_LEN * math.cos(q_dig)
    ax, ay = work_to_arena(*node.pose[:2])
    log(f'rover {mass:.2f} kg, start arena ({ax:.2f}, {ay:.2f}) [{A.zone_of(ax, ay)}], '
        f'lane arena x {args.lane:.2f}, unload at arena y {A.BERM_CENTRE[1] - UNLOAD_BACK:.2f}')

    # ---------------------------------------------------------------- travel
    node.arm_to(L.TRAVEL_Q, L.CARRY_P, 2.5)
    if not args.skip_travel:
        lx = args.lane
        cy = A.BERM_CENTRE[1] - 0.75 - L.PIVOT_X   # arc end, pivot y (route tuned for this)
        R = args.arc_r
        route = [(2.6, 1.5), (3.3, 3.2), (3.9, 3.35), (5.2, 3.35),
                 (lx - R - 0.5, cy + R)]
        route += [(lx - R + R * math.sin(a), cy + R * math.cos(a))
                  for a in [k * math.pi / 2 / 12 for k in range(13)]]
        # Run on down the lane past the arc. Pure pursuit cuts the arc and
        # finishes it late: ending AT the arc's end left the rover 10-34 deg off
        # heading and 0.12-0.24 m off the lane (2026-10-16, two runs), with no
        # room left to straighten. 0.5 m of straight track takes that out, and
        # the cycle then backs up the lane, lane-holding, to its approach point.
        route += [(lx, cy - args.run_in)]
        t0 = node.now()
        node.follow([arena_to_work(*p) for p in route], v=args.travel_v,
                    look=args.travel_look, wmax=args.travel_wmax)
        ax, ay = work_to_arena(*node.pose[:2])
        log(f'travel done in {node.now() - t0:.0f} s sim: arena ({ax:.2f}, {ay:.2f}) '
            f'[{A.zone_of(ax, ay)}], heading error {math.degrees(node.pose[2]):+.1f} deg, '
            f'lane error {node.pose[1] - lane:+.3f} m')
    if args.travel_only:
        node.stop()
        ex.shutdown()
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()
        return

    # ---------------------------------------------------------------- cycles
    results = []
    for k in range(args.cycles):
        rover, cubes = read_world_work()
        x_near = near_face(cubes, rover, lane)
        if x_near is None:
            log('no cubes left in the lane; stopping')
            break
        x_app = x_near - 0.15 - reach - L.BKT_L
        # Never drive to an approach the rover cannot stand on: whole frame
        # inside the arena, with 0.1 m to spare.
        app_y = work_to_arena(x_app, lane)[1]
        if not 0.65 < app_y < A.ARENA_Y - 0.65:
            log(f'approach at arena y {app_y:.2f} is outside the arena; stopping')
            break
        log(f'--- cycle {k + 1}: near face at arena y '
            f'{work_to_arena(x_near, lane)[1]:.2f}, approach at {work_to_arena(x_app, lane)[1]:.2f}')
        node.arm_to(L.CARRY_Q, L.CARRY_P, 2.0)
        if node.pose[0] > x_app:
            node.straight(-0.15, lane, lambda p: p[0] <= x_app, timeout=30)
        node.straight(0.18, lane, lambda p: p[0] >= x_app, timeout=40)
        node.arm_to(q_dig, 0.0, 2.5)
        why = node.straight(0.15, lane, lambda p: p[0] + reach >= x_near + args.push,
                            stall=(1.5, 0.02))
        log(f'push ended: {why}, back wall {node.pose[0] + reach - x_near:+.3f} m past the face')
        node.arm_to(q_dig, L.CARRY_P, 2.0)
        node.arm_to(q_dig - 0.35, L.CARRY_P, 2.0)
        node.straight(-0.15, lane, lambda p: p[0] <= x_app - 0.2, timeout=15)
        # over the top into the hopper
        node.arm_to(L.DUMP_Q, L.CARRY_P, 5.0)
        node.arm_to(L.DUMP_Q, L.POUR_P, 2.0)
        for _ in range(2):
            node.arm_to(L.DUMP_Q, L.POUR_P - 0.25, 0.4)
            node.arm_to(L.DUMP_Q, L.POUR_P, 0.4)
        node.sleep(1.0)
        node.arm_to(L.DUMP_Q, L.CARRY_P, 1.5)
        node.arm_to(L.CARRY_Q, L.CARRY_P, 4.0)
        node.sleep(1.0)
        rover, cubes = read_world_work()
        aboard = sum(L.in_hopper(rover, c) for c in cubes.values())
        # carry: reverse straight up the lane onto the berm target
        node.arm_to(L.TRAVEL_Q, L.CARRY_P, 2.5)
        offs = [float(v) for v in args.unload_strips.split(',')]
        strip = lane + offs[min(k, len(offs) - 1)]     # arena x -> work y, same sign
        edge = berm_near_edge(*read_world_work(), strip)
        x_stop = x_unload if edge is None else max(x_unload, edge + PILE_GAP + L.FRAME_X)
        node.straight(-0.15, strip, lambda p: p[0] <= x_stop, timeout=60)
        unload(node, strip, x_berm_near)
        rover, cubes = read_world_work()
        left = sum(L.in_hopper(rover, c) for c in cubes.values())
        n, vol = berm_score(rover, cubes, args.cube)
        mins = (node.now() - t_start) / 60
        results.append((aboard, left, n, vol, mins))
        log(f'cycle {k + 1} done: {aboard} carried, {left} stuck in the hopper, '
            f'berm target now holds {n} cubes = {vol:.0f} cm3 at {mins:.1f} min sim')

    node.arm_to(L.TRAVEL_Q, L.CARRY_P, 2.5)
    log('cycle | carried | stuck in hopper | in target | volume cm3 | t min')
    for i, r in enumerate(results):
        log(f'  {i + 1:3d} | {r[0]:7d} | {r[1]:15d} | {r[2]:9d} | {r[3]:10.0f} | {r[4]:5.1f}')
    if results:
        _, _, n, vol, mins = results[-1]
        log(f'BCP-mass = {vol:.0f} cm3 / ({mins:.2f} min x {mass:.2f} kg) = '
            f'{vol / (mins * mass):.2f}   (sim minutes; cubes are 0.3 kg, not sand density)')
    ex.shutdown()
    spinner.join(timeout=2.0)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
