#!/usr/bin/env python3
"""
Competition run on the 2027 rulebook replica (arena_layout.py), team CAD rover
(urdf/cac_bot.urdf.xacro): leave the starting zone, cross the obstacle zone,
scoop sand in the excavation zone at the far (east) end, carry it back across
the obstacle zone to the construction zone by the start, and unload it on the
berm target through the front gate. Scores the berm at the end the way the
judges do: volume inside the 1.25 x 0.9 m target, per minute, per kg.

    python3 scripts/gen_competition.py && colcon build --packages-select cac_sim
    ros2 launch cac_sim sim.launch.py model:=cac_bot world:=competition \
        x:=-3.5 y:=1.5 yaw:=0 route_markers:=false gate_stroke:=0.14 gate_jambs:=false
    python3 scripts/spawn_cubes.py --at 3.8 0.65 --cols 4 --rows 3 --benches 1 --pad 3.45 0.65 1.5 0.9
    python3 scripts/competition_mission.py --model cac_bot --scoops 1 --cycles 1   # one scoop
    python3 scripts/competition_mission.py --model cac_bot --scoops 4 --cycles 2   # full autonomy

gate_stroke:=0.14 gate_jambs:=false is the what-if gate. The gate as drawn in the
CAD (0.13 m stroke, 40 mm jambs) lets 0 cubes out: see the front gate section
of the xacro.

THE 2027 CYCLE (re-planned 2026-12-07; the 2026 one dug south of a berm on the
same line). All in ARENA coordinates (SW corner origin, x east):

  out    start (1.0, 4.0) facing east, ease down onto the dig lane y = 3.15 and
         run straight east along it. That line is clear of everything in the
         schematic layout: nearest are the crater at (4.77, 2.14) (edge y 2.38)
         and the boulder at (2.75, 4.22) (edge y 4.07); the rover spans y
         2.89..3.41.
  dig    the pile sits at x 8.14..8.46 in the excavation zone, between the
         crater at (8.73, 2.26) and the boulder at (8.05, 4.03). The rover digs
         FACING EAST, so the work frame below is the world frame.
  carry  back off the pile, turn round (cac_bot turns in place: it pivots
         0.035 m from its origin), run west along the lane to x 3.2, turn
         south through the clear band x ~2.5 between the start and construction
         zones, then west along y 0.75 (the berm centre line) into the
         construction zone, nose first. The boulder at (3.28, 0.59) is why the
         southward leg is at x 2.5 and not further east.
  unload gate_unload(): gate open, agitate, creep back east as cubes come out,
         never letting the drop line leave the target.

EVALUATION HARNESS, NOT AUTONOMY: it servos on /ground_truth/pose and reads
the cube positions from Gazebo, and the travel path is fixed waypoints for the
schematic layout. Replacing those with RTAB-Map localisation and Nav2 on the
LiDAR map is a separate step.

The stand-in rover (model rover, rear gate) is not re-planned for 2027.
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

DIG_HEADING = 0.0                   # world yaw the rover digs along: east
CW, SW = math.cos(-DIG_HEADING), math.sin(-DIG_HEADING)
GRADE = 0.356                       # pad top, see spawn_cubes.py
UNLOAD_STEP = 0.08
# Later cycles must not drive into the pile the earlier ones laid (pushing is
# bulldozing under the rules): the gate's drop line stops this far short of the
# pile's nearest cube centre.
PILE_GAP = 0.12

# Default dig lane and pile, arena m (see the docstring for why here).
LANE_Y = 3.15
CARRY_X = 3.2         # carry: leave the lane westward here, turning south
BAND_X = 2.5          # the southward leg, between start and construction zones
TURN_X = 7.0          # turn-round point on the lane after the scoop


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


def near_face(cubes, rover, lane, half_w=0.22, min_group=1):
    """Work-x of the pile face nearest the rover, in this lane, among cubes
    still on the ground (not in or on the rover) IN THE EXCAVATION ZONE.

    The zone test is not optional: cubes laid on the berm, or spilt on the
    way, must never be taken for the pile (2026-10-16, on the 2026 layout,
    cycle 2 took the berm for the pile and reversed off the arena)."""
    xs = [c[0] for c in cubes.values()
          if abs(c[1] - lane) < half_w and c[2] < GRADE + 0.25
          and not L.on_rover(rover, c)
          and A.zone_of(*work_to_arena(c[0], c[1])) == 'excavation']
    # min_group > 1: a cube counts only with min_group - 1 others in the lane
    # within 0.15 m along it. A LONE cube on firm ground is pushed by a bucket,
    # not scooped: cac_bot shoved one spilt cube 0.72 m down the lane in three
    # empty scoops (2026-10-24), which is also bulldozing.
    if min_group > 1:
        xs = [x for x in xs if sum(abs(x - o) < 0.15 for o in xs) >= min_group]
    return (min(xs) - 0.05) if xs else None


def berm_near_edge(rover, cubes, strip, half_w=0.40):
    """Work-x of the berm cube nearest the rover (largest work-x: the rover
    approaches from +x) IN THIS UNLOAD STRIP (work y = strip), or None while
    the strip is empty."""
    xs = [c[0] for c in cubes.values()
          if A.inside(A.BERM_TARGET, *work_to_arena(c[0], c[1]), margin=-0.4)
          and abs(c[1] - strip) < half_w and not L.on_rover(rover, c)]
    return max(xs) if xs else None


# ---------------------------------------------------------------- cac_bot
# Its bucket holds one row of cubes, so a cycle is one or more scoops. The gate
# is at the FRONT (the CAD as drawn), so it faces the berm to unload: drive in
# nose first, open the gate, and creep back out with it open so the load runs
# down the floor onto the ground ahead.
GATE_DROP = 0.10      # cubes land about this far out from the gate face (gate stream)
# The unload creeps back UNLOAD_STEP with an agitate() per step. 7 aboard took
# 4 steps at 3 agitate reps and 8 at 2 (gate 0.16, 2026-10-24), so the creep may
# run to 0.5 m; the target-edge stop still holds.
FRONT_SPREAD = 0.50
AGITATE_REPS = 3
STALL_SHAKES = 4      # agitations in a row that free nothing before giving up


def gate_reach():
    """base_footprint to the gate face, m, along the way the load leaves."""
    return L.BODY_FRONT if L.GATE_FRONT else -L.BODY_REAR


def gate_unload(node, strip, x_limit):
    """Gate toward the berm (front gate: work heading pi; rear gate: heading 0),
    gate open: agitate in place, and creep away from the load (work +x either
    way) one UNLOAD_STEP only once something has come out, to clear the spot
    it landed on. Stops when the hopper is empty, after STALL_SHAKES
    agitations in a row free nothing, at FRONT_SPREAD of creep, or when the drop
    line would leave the target (past x_limit, the near edge in work x).
    Creeping every step regardless ran out of spread with half the load aboard
    (2026-10-24: 3 of 6 and 2 of 6 out at gate 0.16 / 0.14). Returns cubes still aboard."""
    heading = math.pi if L.GATE_FRONT else 0.0
    fwd = -1 if L.GATE_FRONT else 1      # sign of v that moves the rover work +x
    node.gate = L.GATE_OPEN
    node.sleep(2.0)
    x0 = node.pose[0]
    rover, cubes = read_world_work()
    aboard = {n for n, c in cubes.items() if L.in_hopper(rover, c)}
    out_before, idle = 0, 0
    x_hold = x0
    while True:
        rover, cubes = read_world_work()
        left = sum(L.in_hopper(rover, c) for c in cubes.values())
        out = len(aboard) - sum(1 for n in aboard if L.in_hopper(rover, cubes[n]))
        if out > out_before:
            idle = 0
        drop = node.pose[0] - gate_reach() - GATE_DROP      # where the stream lands, work x
        why = ('empty' if left == 0 else 'no progress' if idle >= STALL_SHAKES
               else 'spread limit' if node.pose[0] - x0 >= FRONT_SPREAD
               else 'target edge' if drop + UNLOAD_STEP > x_limit else None)
        if why:
            break
        if out > out_before:
            x_hold += UNLOAD_STEP
            node.straight(fwd * 0.08, strip, lambda p: p[0] >= x_hold, timeout=5, heading=heading)
        elif node.pose[0] > x_hold + 0.03:
            # Each agitate() walks the rover ~0.09 m back (2026-10-24), which used
            # up the spread with most of the load aboard. Return to the spot the
            # last cube came out at: never nearer the dropped load than it was.
            node.straight(-fwd * 0.06, strip, lambda p: p[0] <= x_hold, timeout=5, heading=heading)
        elif node.pose[0] < x_hold - 0.03:
            # drifted onto the load: back off it
            node.straight(fwd * 0.06, strip, lambda p: p[0] >= x_hold, timeout=5, heading=heading)
        out_before = out
        node.get_logger().info(f'  unload: {out}/{len(aboard)} out, creep {node.pose[0] - x0:+.2f} m')
        node.agitate(reps=AGITATE_REPS, toward=1 if L.GATE_FRONT else -1)
        idle += 1
        node.sleep(1.0)
    node.gate = 0.0
    node.sleep(1.5)
    node.get_logger().info(f'unload stopped: {why}, crept {node.pose[0] - x0:.2f} m, {left} still aboard')
    if left:
        rover, cubes = read_world_work()
        stuck = [L.rover_frame(rover, c) for c in cubes.values() if L.in_hopper(rover, c)]
        node.get_logger().info('  still aboard, rover frame x y z: ' + '  '.join(
            f'({x:+.2f} {y:+.2f} {z:.2f})' for x, y, z in sorted(stuck)))
    return left


def scoop(node, lane, q_dig, reach, push, log):
    """One dig and dump into the hopper, from wherever the rover is on the lane
    facing the pile. Returns False when the lane has no pile left."""
    rover, cubes = read_world_work()
    # Only cubes that fit between the bucket's side walls (inner +-0.145, less
    # half a cube) count as the face. At 0.15 a stray half over a side wall was
    # "the face", and the bucket only shoved it (2026-10-24: three empty scoops).
    x_near = near_face(cubes, rover, lane, half_w=0.09, min_group=2)
    if x_near is None:
        return False
    x_app = x_near - 0.15 - reach - L.bucket_length()
    node.arm_to(L.CARRY_Q, 2.0)
    if node.pose[0] > x_app:
        node.straight(-0.15, lane, lambda p: p[0] <= x_app, timeout=30)
    node.straight(0.18, lane, lambda p: p[0] >= x_app, timeout=40)
    node.arm_to(q_dig, 2.0)
    why = node.straight(0.15, lane, lambda p: p[0] + reach >= x_near + push,
                        stall=(1.5, 0.02))
    log(f'  scoop at face arena x {work_to_arena(x_near, lane)[0]:.2f}: push ended {why}, '
        f'back wall {node.pose[0] + reach - x_near:+.3f} m past the face')
    node.arm_to(L.CARRY_Q, 2.0)
    node.straight(-0.15, lane, lambda p: p[0] <= x_app - 0.1, timeout=15)
    rover, cubes = read_world_work()
    before = {n for n, c in cubes.items() if L.in_hopper(rover, c)}
    held = {n for n, c in cubes.items() if L.in_bucket(rover, c, node.q)}
    node.dump()
    node.sleep(1.0)
    rover, cubes = read_world_work()
    after = {n for n, c in cubes.items() if L.in_hopper(rover, c)}
    spilt = [n for n in held if n not in after and not L.on_rover(rover, cubes[n])]
    log(f'  {len(held)} in the bucket after the lift, {len(after - before)} new in the hopper, '
        f'{len(spilt)} spilt on the ground')
    return True


def carry_route(lane_y, strip_y, x_from):
    """Arena waypoints for the PIVOT point, lane -> construction zone, heading
    west at the end along the unload strip (arena y)."""
    pts = [(x_from, lane_y), (CARRY_X, lane_y), (BAND_X, lane_y - 0.6),
           (BAND_X, strip_y + 0.6), (BAND_X - 0.35, strip_y + 0.05), (BAND_X - 0.6, strip_y)]
    return pts


def cac_bot_cycles(node, args, lane, q_dig, reach, t_start, log):
    offs = [float(v) for v in args.unload_strips.split(',')]
    x_turn = arena_to_work(TURN_X, args.lane)[0]
    # first load: drop line on the berm centre; later ones queue east of it
    x_unload = arena_to_work(A.BERM_CENTRE[0], 0)[0] + gate_reach() + GATE_DROP
    x_berm_near = arena_to_work(A.BERM_TARGET[1], 0)[0]     # east edge: the drop never passes it
    results = []
    for k in range(args.cycles):
        log(f'--- cycle {k + 1}')
        if k > 0:
            # back out east and return along the reverse of the carry route
            strip_a = A.BERM_CENTRE[1] + offs[min(k - 1, len(offs) - 1)]
            back = list(reversed(carry_route(args.lane, strip_a, TURN_X)))
            node.straight(-0.18, node.pose[1], lambda p: p[0] >= arena_to_work(BAND_X - 0.6, 0)[0],
                          timeout=40, heading=math.pi)
            node.align(0.0)
            node.follow([arena_to_work(*p) for p in back[1:]] +
                        [arena_to_work(TURN_X + 0.4, args.lane)])
        n_scoops = 0
        for _ in range(args.scoops):
            rover, cubes = read_world_work()
            aboard = sum(L.in_hopper(rover, c) for c in cubes.values())
            if aboard >= args.hopper_cap:
                break
            if not scoop(node, lane, q_dig, reach, args.push, log):
                break
            n_scoops += 1
        rover, cubes = read_world_work()
        aboard = sum(L.in_hopper(rover, c) for c in cubes.values())
        if n_scoops == 0 and aboard == 0:
            log('no cubes left in the lane; stopping')
            break
        log(f'  {n_scoops} scoops, {aboard} in the hopper')
        node.arm_to(L.TRAVEL_Q, 2.5)
        # carry: back off the pile, turn round, drive back west and into the
        # construction zone nose first
        strip_a = A.BERM_CENTRE[1] + offs[min(k, len(offs) - 1)]
        strip = arena_to_work(0, strip_a)[1]
        node.straight(-0.18, lane, lambda p: p[0] <= x_turn, timeout=60)
        node.align(math.pi)
        t0 = node.now()
        node.follow([arena_to_work(*p) for p in carry_route(args.lane, strip_a, TURN_X)],
                    v=args.travel_v, look=args.travel_look, wmax=args.travel_wmax)
        node.align(math.pi)
        edge = berm_near_edge(*read_world_work(), strip)
        x_stop = x_unload if edge is None else max(x_unload, edge + PILE_GAP + gate_reach() + GATE_DROP)
        node.straight(0.15, strip, lambda p: p[0] <= x_stop, timeout=60, heading=math.pi)
        ax, ay = work_to_arena(*node.pose[:2])
        log(f'  carry done in {node.now() - t0:.0f} s sim: arena ({ax:.2f}, {ay:.2f}) '
            f'[{A.zone_of(ax, ay)}], heading error {math.degrees(wrap(node.pose[2] - math.pi)):+.1f} deg')
        gate_unload(node, strip, x_berm_near)
        rover, cubes = read_world_work()
        left = sum(L.in_hopper(rover, c) for c in cubes.values())
        n, vol = berm_score(rover, cubes, args.cube)
        mins = (node.now() - t_start) / 60
        results.append((aboard, left, n, vol, mins))
        log(f'cycle {k + 1} done: {aboard} carried, {left} stuck in the hopper, '
            f'berm target now holds {n} cubes = {vol:.0f} cm3 at {mins:.1f} min sim')
    # clear of the load, so the berm stands on its own at the end
    node.straight(-0.15, node.pose[1], lambda p: p[0] >= x_berm_near + gate_reach() + 0.25, timeout=20, heading=math.pi)
    return results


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
    urdf = subprocess.run(['xacro', os.path.join(pkg, 'urdf', f'{L.MODEL}.urdf.xacro')],
                          capture_output=True, text=True).stdout
    return sum(float(m) for m in re.findall(r'<mass value="([0-9.eE+-]+)"', urdf))



def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='cac_bot', choices=['cac_bot'],
                    help='which urdf/<model>.urdf.xacro is in the sim (sim.launch.py model:=); '
                         'the stand-in rover is not re-planned for 2027')
    ap.add_argument('--scoops', type=int, default=3,
                    help='dig-and-dump scoops per cycle (the bucket takes one row)')
    ap.add_argument('--hopper-cap', type=int, default=6,
                    help='stop scooping at this many aboard. 2026-10-24: the scoop '
                         'that took it from 4 past 6 lifted 4, delivered 2 and spilt 2 on the lane, '
                         'and the next two scoops then went for those strays and got nothing')
    ap.add_argument('--lane', type=float, default=LANE_Y,
                    help='arena y of the dig lane: the pile centre (between two cube columns)')
    ap.add_argument('--cycles', type=int, default=2,
                    help='dig-carry-unload cycles; 2 is the team plan (and the rulebook minimum for Full Autonomy)')
    ap.add_argument('--cube', type=float, default=0.10)
    ap.add_argument('--push', type=float, default=0.03)
    ap.add_argument('--floor-depth', type=float, default=None)
    ap.add_argument('--travel-v', type=float, default=0.20, help='travel speed, m/s')
    ap.add_argument('--travel-look', type=float, default=0.45, help='pure pursuit look-ahead, m')
    ap.add_argument('--travel-wmax', type=float, default=0.8, help='travel turn-rate cap, rad/s')
    ap.add_argument('--travel-only', action='store_true', help='stop after the outbound travel (tuning runs)')
    ap.add_argument('--unload-strips', default='0,0.30',
                    help="arena-y offset from the berm centre of each cycle's unload strip; the last "
                         'one repeats. The gate opening is 0.22-0.30 m wide, the target 0.9 m deep')
    ap.add_argument('--skip-travel', action='store_true',
                    help='start from wherever the rover is, already on the lane facing east')
    args = ap.parse_args()
    L.use_model(args.model, 'front')
    if args.floor_depth is None:
        args.floor_depth = L.FLOOR_DEPTH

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

    lane = arena_to_work(0.0, args.lane)[1]          # work y of the lane
    q_dig, reach = L.dig_geometry(args.floor_depth)
    ax, ay = work_to_arena(*node.pose[:2])
    log(f'rover {mass:.2f} kg, start arena ({ax:.2f}, {ay:.2f}) [{A.zone_of(ax, ay)}], '
        f'dig lane arena y {args.lane:.2f}, berm target centre {A.BERM_CENTRE}')

    # ---------------------------------------------------------------- travel
    node.arm_to(L.TRAVEL_Q, 2.5)
    if not args.skip_travel:
        # ease off the start zone onto the lane, then straight east; stop well
        # short of the pile: scoop() makes the final approach on the lane
        route = [(ax, ay), (ax + 1.0, ay - 0.25), (ax + 2.0, args.lane), (TURN_X, args.lane)]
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
    results = cac_bot_cycles(node, args, lane, q_dig, reach, t_start, log)

    node.arm_to(L.TRAVEL_Q, 2.5)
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
