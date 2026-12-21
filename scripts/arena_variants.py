#!/usr/bin/env python3
"""
Arena VARIATIONS for testing autonomy: each one a world file, its heightmap and
a layout.json (obstacles + start pose, the ground truth the evaluator scores
against) written into a run directory. Nothing here is ever read by the
autonomy stack: the rover gets only what its sensors see.

    python3 scripts/arena_variants.py --preset random --seed 3 --out /tmp/cac_runs/random_3
    python3 scripts/arena_variants.py --list
    ros2 launch cac_sim autonomy.launch.py variant:=random seed:=3      # does the above itself

PRESETS (rulebook 2027, Arena Specifications 3-4: at least three boulders of
30-40 cm and at least three craters up to 40-50 cm wide in the obstacle zone;
similar or smaller boulders may be in the excavation zone; none in the start
zone; the judges build "a slalom route")

  schematic      the rulebook diagram's layout (arena_layout.SCHEMATIC_*)
  random         3-6 boulders, 3-4 craters anywhere in the obstacle zone
  dense          8 boulders, 4 craters, 0.75 m minimum gaps
  slalom         three rows of boulders across the field with the gap
                 alternating north / south, craters in the gaps' approaches
  crater_route   random, plus a crater ON the straight line from the start
                 zone to the excavation zone (a planar lidar cannot see it)
  exc_rocks      random, plus boulders and a crater in the excavation zone
                 around the dig strip
  open           the rule minimum: 3 boulders, 3 craters, wide gaps

STRESS presets, deliberately OUTSIDE the rulebook (generalisation checks):

  oversize       4 boulders of 44-54 cm, 4 craters 54-64 cm wide, 15-25 cm deep
  crowded        10 boulders, 6 craters, 0.7 m gaps, 2 rocks in the excavation zone

The START is random too (Construction Protocol 3: "starting direction and
location will be randomly selected"): anywhere in the start zone that keeps
the footprint inside it, clear of the marker plates, heading N, S, E or W.

Every layout must be PASSABLE for cac_bot: a grid search with the rover's
half-width plus a margin must reach the excavation zone and the construction
zone from the start, and so must the rover's BOX turning no tighter than
0.40 m with 0.10 m to spare (drivable(), since 2026-12-21). An impassable draw is redrawn (attempt k uses seed
* 1000 + k), because an unwinnable arena tests nothing.
"""

import argparse
import json
import math
import os
import random
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import arena_layout as A          # noqa: E402
import gen_competition as G       # noqa: E402

PRESETS = ['schematic', 'random', 'dense', 'slalom', 'crater_route', 'exc_rocks', 'open']
# OUTSIDE the rulebook: does the autonomy generalise past what it was tuned on?
STRESS_PRESETS = ['oversize', 'crowded']
ALL_PRESETS = PRESETS + STRESS_PRESETS

# cac_bot, from base_footprint: arm folded (travel), body and wheels
ROVER_HALF_W = 0.27
ROVER_FRONT, ROVER_REAR = 0.50, 0.25
PASS_MARGIN = 0.12        # beyond the half-width, for the passability search
MARKER_KEEP = 0.15        # footprint clearance to a marker plate at the start


def _free(placed, x, y, r, gap):
    return all(math.hypot(x - ox, y - oy) > r + orr + gap for ox, oy, orr in placed)


def _in_obstacle_zone(x, y, r):
    """Fully inside the obstacle zone, out of the start and construction zones
    (with r + 0.3 m of room), and not on the arena edge."""
    if not (0.4 <= x <= A.EXCAVATION_X0 - 0.3 and 0.4 <= y <= A.ARENA_Y - 0.4):
        return False
    return not (A.inside(A.START, x, y, -r - 0.3) or A.inside(A.CONSTRUCTION, x, y, -r - 0.3))


def _scatter(rng, placed, n, kind, gap, zone='obstacle', box=None, r_range=None, depth_range=(0.08, 0.22)):
    out = []
    for _ in range(n):
        for _attempt in range(800):
            if box:
                x, y = rng.uniform(box[0], box[1]), rng.uniform(box[2], box[3])
            elif zone == 'obstacle':
                x, y = rng.uniform(0.4, A.EXCAVATION_X0 - 0.3), rng.uniform(0.4, A.ARENA_Y - 0.4)
            else:
                x, y = rng.uniform(A.EXCAVATION_X0 + 0.3, A.ARENA_X - 0.3), rng.uniform(0.4, A.ARENA_Y - 0.4)
            if r_range:
                r = rng.uniform(*r_range)
            elif kind == 'crater':
                r = rng.uniform(0.20, 0.25)
            elif zone == 'obstacle':
                r = rng.uniform(0.15, 0.20)         # 30-40 cm
            else:
                r = rng.uniform(0.11, 0.17)         # "similar or smaller"
            if zone == 'obstacle' and not _in_obstacle_zone(x, y, r):
                continue
            if not _free(placed, x, y, r * (1.35 if kind == 'crater' else 1.0), gap):
                continue
            placed.append((x, y, r))
            out.append((x, y, r, rng.uniform(*depth_range)) if kind == 'crater' else (x, y, r))
            break
    return out


def draw_layout(preset, rng):
    """(craters, boulders) in arena coordinates for one draw of a preset."""
    if preset == 'schematic':
        return list(A.SCHEMATIC_CRATERS), list(A.SCHEMATIC_BOULDERS)
    placed, craters, boulders = [], [], []
    gap = {'dense': 0.75, 'open': 1.3}.get(preset, 0.95)
    if preset == 'slalom':
        # rows across the field; each row leaves one ~1.1 m gap, alternating sides
        for k, x in enumerate((2.9, 4.5, 6.1)):
            gap_y = 4.0 if k % 2 == 0 else 1.0
            ys = [y for y in (0.45, 1.25, 2.05, 2.85, 3.65, 4.45) if abs(y - gap_y) > 0.6]
            for y in ys:
                r = rng.uniform(0.15, 0.20)
                xx, yy = x + rng.uniform(-0.08, 0.08), y + rng.uniform(-0.08, 0.08)
                placed.append((xx, yy, r))
                boulders.append((xx, yy, r))
            # a crater in front of every second gap, off the straight line through it
            if k != 1:
                c = _scatter(rng, placed, 1, 'crater', 0.55,
                             box=(x - 1.0, x - 0.6, gap_y - 0.9, gap_y + 0.9))
                craters += c
        craters += _scatter(rng, placed, 3 - len(craters), 'crater', 0.95)
        return craters, boulders
    if preset == 'oversize':
        craters += _scatter(rng, placed, 4, 'crater', 0.9, r_range=(0.27, 0.32), depth_range=(0.15, 0.25))
        boulders += _scatter(rng, placed, 4, 'boulder', 0.9, r_range=(0.22, 0.27))
        boulders += [b for b in A.SCHEMATIC_BOULDERS if b[0] > A.EXCAVATION_X0]
        craters += [c for c in A.SCHEMATIC_CRATERS if c[0] > A.EXCAVATION_X0]
        return craters, boulders
    if preset == 'crowded':
        craters += _scatter(rng, placed, 6, 'crater', 0.7)
        boulders += _scatter(rng, placed, 10, 'boulder', 0.7)
        boulders += _scatter(rng, placed, 2, 'boulder', 0.8, zone='excavation')
        return craters, boulders
    nb = {'dense': 8, 'open': 3}.get(preset, rng.randint(3, 6))
    nc = {'dense': 4, 'open': 3}.get(preset, rng.randint(3, 4))
    if preset == 'crater_route':
        # on the straight line from the start-zone centre to the excavation-zone centre
        sx, sy = (A.START[0] + A.START[1]) / 2, (A.START[2] + A.START[3]) / 2
        ex, ey = (A.EXCAVATION[0] + A.EXCAVATION[1]) / 2, A.ARENA_Y / 2
        for _attempt in range(200):
            t = rng.uniform(0.3, 0.7)
            x, y, r = sx + t * (ex - sx), sy + t * (ey - sy), rng.uniform(0.22, 0.25)
            if _in_obstacle_zone(x, y, r):
                placed.append((x, y, r))
                craters.append((x, y, r, rng.uniform(0.10, 0.22)))
                break
        nc -= 1
    craters += _scatter(rng, placed, nc, 'crater', gap)
    boulders += _scatter(rng, placed, nb, 'boulder', gap)
    if preset == 'exc_rocks':
        boulders += _scatter(rng, placed, 3, 'boulder', 0.8, zone='excavation')
        craters += _scatter(rng, placed, 1, 'crater', 0.8, zone='excavation')
    else:
        # the schematic's excavation-zone obstacles stay, as in arena_layout.random_layout
        boulders += [b for b in A.SCHEMATIC_BOULDERS if b[0] > A.EXCAVATION_X0]
        craters += [c for c in A.SCHEMATIC_CRATERS if c[0] > A.EXCAVATION_X0]
    return craters, boulders


# ---------------------------------------------------------------- dig pile
# The sim's stand-in for the excavation-zone regolith: a block of 0.10 m cubes
# (spawn_cubes.py) on a flat pad that also covers the run-in from the west. It
# is placed at random in the excavation zone with a clear approach lane from
# the obstacle zone; the rover has to FIND it (scripts/autonomous_mission.py).
PILE_COLS, PILE_ROWS, PILE_LAYERS = 4, 3, 2
PILE_HALF_Y, PILE_HALF_X = 0.22, 0.17
PILE_SCHEMATIC = (8.3, 3.15)


def draw_pile(rng, craters, boulders, preset):
    if preset == 'schematic':
        return PILE_SCHEMATIC
    obs = [(x, y, r) for x, y, r, *_ in craters] + [tuple(b[:3]) for b in boulders]
    for _attempt in range(2000):
        x, y = rng.uniform(8.0, 8.5), rng.uniform(0.9, A.ARENA_Y - 0.9)
        lane_half = ROVER_HALF_W + 0.25
        ok = True
        for ox, oy, orr in obs:
            # the pile, its pad and the approach lane from x 6.8 must be clear
            if ox > 6.8 - orr and ox < x + PILE_HALF_X + 0.35 + orr and abs(oy - y) < lane_half + orr:
                ok = False
                break
            if math.hypot(ox - x, oy - y) < orr + 0.55:
                ok = False
                break
        if ok:
            return x, y
    return None


# ---------------------------------------------------------------- start pose
MARKER_PLATES = [(x, y) for _id, x, y, _yaw in G.MARKERS]


def footprint(x, y, yaw, pad=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * fx - s * fy, y + s * fx + c * fy)
            for fx, fy in ((ROVER_FRONT + pad, ROVER_HALF_W + pad), (ROVER_FRONT + pad, -ROVER_HALF_W - pad),
                           (-ROVER_REAR - pad, -ROVER_HALF_W - pad), (-ROVER_REAR - pad, ROVER_HALF_W + pad))]


def _seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-12)))
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def _clear_of_markers(x, y, yaw):
    """The footprint keeps MARKER_KEEP from every plate centre (0.125 m half-width)."""
    poly = footprint(x, y, yaw)
    for px, py in MARKER_PLATES:
        inside = A.inside((min(q[0] for q in poly), max(q[0] for q in poly),
                           min(q[1] for q in poly), max(q[1] for q in poly)), px, py)
        edge = min(_seg_dist((px, py), poly[i], poly[(i + 1) % 4]) for i in range(4))
        if inside or edge < 0.125 + MARKER_KEEP:
            return False
    return True


TURN_PIVOT_X = 0.30        # m ahead of base_footprint: where cac_bot turns in place
                           # (loader_mission.PIVOT_X, measured)
TURN_OPEN = 0.30           # m the turn may sweep past the start zone's OPEN (south, east) edges


def turn_clear(x, y, yaw):
    """Can the rover turn a full circle in place here (the mission's tag search does,
    before it knows where it is)? The swept disc about the pivot must keep 0.05 m
    off the west and north walls and MARKER_KEEP off the wall plates, and stay within
    TURN_OPEN of the zone's open edges. 2026-12-21: a start 0.65 m off the north wall
    swung the tail up the wall during the tag search (12 deg tilt, localizer refused
    every view, no anchor)."""
    px, py = x + TURN_PIVOT_X * math.cos(yaw), y + TURN_PIVOT_X * math.sin(yaw)
    r = math.hypot(ROVER_REAR + TURN_PIVOT_X, ROVER_HALF_W)
    x0, x1, y0, y1 = A.START
    if px - r < x0 + 0.05 or py + r > y1 - 0.05 or px + r > x1 + TURN_OPEN or py - r < y0 - TURN_OPEN:
        return False
    return all(math.hypot(mx - px, my - py) > r + 0.125 + MARKER_KEEP for mx, my in MARKER_PLATES)


def draw_start(rng):
    """(x, y, yaw) arena: footprint inside the start zone, clear of the plates,
    room to turn in place, heading N / S / E / W."""
    for _attempt in range(2000):
        yaw = rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2])
        x = rng.uniform(A.START[0] + 0.3, A.START[1] - 0.3)
        y = rng.uniform(A.START[2] + 0.3, A.START[3] - 0.3)
        if all(A.inside(A.START, qx, qy, 0.05) for qx, qy in footprint(x, y, yaw)) \
                and _clear_of_markers(x, y, yaw) and turn_clear(x, y, yaw):
            return x, y, yaw
    raise RuntimeError('no start pose fits the start zone')


# ---------------------------------------------------------------- passability
def passable(craters, boulders, start, res=0.05):
    """Grid search: can a disc of the rover's half-width + PASS_MARGIN get from the
    start to the excavation zone, and back to the construction zone? Narrower
    than the turning footprint on purpose (the rover can drive a gap it could not
    turn round in), so it rejects only arenas no rover could cross."""
    rad = ROVER_HALF_W + PASS_MARGIN
    nx, ny = int(A.ARENA_X / res), int(A.ARENA_Y / res)
    obs = [(x, y, r) for x, y, r, *_ in craters] + list(boulders)
    blocked = [[False] * ny for _ in range(nx)]
    for i in range(nx):
        for j in range(ny):
            x, y = (i + 0.5) * res, (j + 0.5) * res
            if min(x, y, A.ARENA_X - x, A.ARENA_Y - y) < rad:
                blocked[i][j] = True
            elif any(math.hypot(x - ox, y - oy) < orr + rad for ox, oy, orr in obs):
                blocked[i][j] = True
    si, sj = int(start[0] / res), int(start[1] / res)
    if blocked[si][sj]:
        return False
    seen = [[False] * ny for _ in range(nx)]
    seen[si][sj] = True
    q = deque([(si, sj)])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and not seen[a][b] and not blocked[a][b]:
                seen[a][b] = True
                q.append((a, b))
    reach_exc = any(seen[i][j] for i in range(int((A.EXCAVATION_X0 + rad) / res), nx) for j in range(ny))
    c = A.CONSTRUCTION
    reach_con = any(seen[i][j] for i in range(int(c[0] / res), int(c[1] / res))
                    for j in range(int(c[2] / res), int(c[3] / res)))
    return reach_exc and reach_con


# The disc test above treats the rover as something that can turn on the spot.
# It cannot: it is a ~0.75 x 0.56 m box (servo bot, arm tucked: +0.44 / -0.24,
# +-0.28; cac_bot with the bucket folded reaches +0.50 / -0.25) that turns no
# tighter than 0.40 m (the Nav2 Hybrid-A* minimum). 2026-12-21: slalom seed 2
# passed the disc test, but its first two rows were 1.16 m apart edge to edge,
# so the rover had to turn 90 deg and run 2 m south between them with ~0.3 m to
# spare. drivable() searches that box with that turn, with a margin.
DRIVE_FRONT, DRIVE_REAR, DRIVE_HALF_W = 0.50, 0.25, 0.28
DRIVE_TURN_R = 0.40
DRIVE_MARGIN = 0.10        # beyond the box. Checked: slalom 2 clears 0.20, slalom 1 0.15,
                           # dense 2 0.10 (fails 0.15) and all three were driven in the sim.
                           # The 0.10 m lattice is a few cm stricter than the exact geometry.
DRIVE_RES, DRIVE_HEADINGS = 0.10, 16


def _box_dist(px, py, yaw, ox, oy, front, rear, half):
    """Distance from point(s) (ox, oy) to the rover box at (px, py, yaw); 0 inside."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = ox - px, oy - py
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ex = np.maximum(np.maximum(lx - front, -rear - lx), 0.0)
    ey = np.maximum(np.abs(ly) - half, 0.0)
    return np.hypot(ex, ey)


def drivable(craters, boulders, start, margin=DRIVE_MARGIN, front=DRIVE_FRONT, rear=DRIVE_REAR,
             half=DRIVE_HALF_W, turn_r=DRIVE_TURN_R, res=DRIVE_RES, nh=DRIVE_HEADINGS):
    """Lattice search over (x, y, heading) for the rover BOX: straight steps and
    arcs of radius turn_r, forward and reverse (Reeds-Shepp, as the planner).
    Every pose (and each step's midpoint) keeps `margin` from boulders and craters
    and stays inside the arena. True if, from the start pose, the box reaches the
    excavation zone's west edge AND the construction zone (moves are reversible,
    so the way back is the way out)."""
    nx, ny = int(round(A.ARENA_X / res)), int(round(A.ARENA_Y / res))
    obs = [(x, y, r) for x, y, r, *_ in craters] + [tuple(b[:3]) for b in boulders]
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res, indexing='ij')

    def free_at(x, y, yaw):
        ok = np.ones(np.shape(x), bool)
        for ox, oy, r in obs:
            ok &= _box_dist(x, y, yaw, ox, oy, front, rear, half) > r + margin
        c, s = np.cos(yaw), np.sin(yaw)
        for fx, fy in ((front, half), (front, -half), (-rear, -half), (-rear, half)):
            cx, cy = x + c * fx - s * fy, y + s * fx + c * fy
            ok &= (cx > 0) & (cx < A.ARENA_X) & (cy > 0) & (cy < A.ARENA_Y)
        return ok

    yaws = [2 * math.pi * h / nh for h in range(nh)]
    free = np.stack([free_at(X, Y, yw) for yw in yaws], axis=2)
    dth = 2 * math.pi / nh
    arc = turn_r * dth                       # step length for one heading increment
    moves = []                               # (dx, dy in rover frame, dheading, mid (dx, dy, dth))
    for d in (1, -1):
        moves.append((d * arc, 0.0, 0, (d * arc / 2, 0.0, 0.0)))
        for t in (1, -1):                    # steer left / right
            # along the circle centred (0, t * turn_r) in the rover frame: forward
            # turns the heading by t * dth, reverse by -t * dth
            mx, my = turn_r * math.sin(dth), t * turn_r * (1 - math.cos(dth))
            hx, hy = turn_r * math.sin(dth / 2), t * turn_r * (1 - math.cos(dth / 2))
            moves.append((d * mx, my, d * t, (d * hx, hy, d * t * dth / 2)))

    def cell(x, y):
        return int(math.floor(x / res)), int(math.floor(y / res))

    sh = int(round(start[2] / dth)) % nh
    si, sj = cell(start[0], start[1])
    if not (0 <= si < nx and 0 <= sj < ny) or not free_at(start[0], start[1], start[2]):
        return False
    seen = np.zeros((nx, ny, nh), bool)
    seen[si, sj, sh] = True
    q = deque([(si, sj, sh)])
    while q:
        i, j, h = q.popleft()
        x, y, yw = (i + 0.5) * res, (j + 0.5) * res, yaws[h]
        c, s = math.cos(yw), math.sin(yw)
        for mx, my, dh, (hx, hy, hth) in moves:
            a, b = cell(x + c * mx - s * my, y + s * mx + c * my)
            h2 = (h + dh) % nh
            if not (0 <= a < nx and 0 <= b < ny) or seen[a, b, h2] or not free[a, b, h2]:
                continue
            if not free_at(x + c * hx - s * hy, y + s * hx + c * hy, yw + hth):
                continue
            seen[a, b, h2] = True
            q.append((a, b, h2))
    reach = seen.any(axis=2)
    reach_exc = reach[int((A.EXCAVATION_X0 - 0.6) / res):, :].any()   # the pile look-out line
    c = A.CONSTRUCTION
    reach_con = reach[int(c[0] / res):int(c[1] / res), int(c[2] / res):int(c[3] / res)].any()
    return bool(reach_exc and reach_con)


def make_variant(preset, seed, out_dir, build=True):
    """Draw a passable layout + start, write world.sdf, terrain.png, layout.json
    into out_dir. Returns the layout dict."""
    if preset not in ALL_PRESETS:
        raise ValueError(f'unknown preset {preset!r}; one of {ALL_PRESETS}')
    for k in range(50):
        rng = random.Random(seed * 1000 + k)
        craters, boulders = draw_layout(preset, rng)
        start = draw_start(rng)
        n_obs_b = sum(1 for b in boulders if A.zone_of(b[0], b[1]) == 'obstacle')
        n_obs_c = sum(1 for c in craters if A.zone_of(c[0], c[1]) == 'obstacle')
        # the diagram itself draws only two obstacle-zone craters; it is kept as drawn
        counts_ok = preset == 'schematic' or (n_obs_b >= 3 and n_obs_c >= 3)
        pile = draw_pile(rng, craters, boulders, preset)
        # the disc test is cheap and rejects the hopeless draws; the box test
        # (drivable, ~5 s) is the real one
        if counts_ok and pile and passable(craters, boulders, start) \
                and drivable(craters, boulders, start):
            break
    else:
        raise RuntimeError(f'{preset} seed {seed}: no passable draw in 50 attempts')
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)
    world_start = A.to_world(start[0], start[1])
    layout = {
        'preset': preset, 'seed': seed, 'attempt': k,
        'craters': [{'x': c[0], 'y': c[1], 'r': c[2], 'depth': c[3], 'zone': A.zone_of(c[0], c[1])}
                    for c in craters],
        'boulders': [{'x': b[0], 'y': b[1], 'r': b[2], 'zone': A.zone_of(b[0], b[1])} for b in boulders],
        'start': {'x': start[0], 'y': start[1], 'yaw': start[2],
                  'world_x': world_start[0], 'world_y': world_start[1]},
        'pile': {'x': pile[0], 'y': pile[1], 'cols': PILE_COLS, 'rows': PILE_ROWS,
                 'layers': PILE_LAYERS, 'world_x': A.to_world(*pile)[0], 'world_y': A.to_world(*pile)[1]},
        'frame': 'arena (0,0 = SW corner); world = arena - (4.5, 2.5)',
    }
    if build:
        png = os.path.join(out_dir, 'terrain.png')
        sdf, peak = G.build_world(craters, boulders, seed, png_path=png, png_uri=png)
        open(os.path.join(out_dir, 'world.sdf'), 'w').write(sdf)
        layout['terrain_peak'] = peak
    json.dump(layout, open(os.path.join(out_dir, 'layout.json'), 'w'), indent=1)
    return layout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', default='random')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', help='run directory (world.sdf, terrain.png, layout.json)')
    ap.add_argument('--list', action='store_true', help='print the presets and exit')
    ap.add_argument('--no-build', action='store_true', help='layout.json only (fast; for checks)')
    a = ap.parse_args()
    if a.list:
        print('\n'.join(PRESETS) + '\n# outside the rulebook:\n' + '\n'.join(STRESS_PRESETS))
        return
    out = a.out or os.path.join('/tmp', 'cac_runs', f'{a.preset}_{a.seed}')
    lay = make_variant(a.preset, a.seed, out, build=not a.no_build)
    s = lay['start']
    print(f'{a.preset} seed {a.seed} (attempt {lay["attempt"]}) -> {out}')
    print(f'  start arena ({s["x"]:.2f}, {s["y"]:.2f}) heading {math.degrees(s["yaw"]):.0f} deg; '
          f'launch x:={s["world_x"]:.3f} y:={s["world_y"]:.3f} yaw:={s["yaw"]:.4f}')
    pl = lay['pile']
    print(f'  pile    ({pl["x"]:.2f}, {pl["y"]:.2f}) world ({pl["world_x"]:.3f}, {pl["world_y"]:.3f})')
    for c in lay['craters']:
        print(f'  crater  ({c["x"]:.2f}, {c["y"]:.2f}) {200 * c["r"]:.0f} cm, {100 * c["depth"]:.0f} cm deep [{c["zone"]}]')
    for b in lay['boulders']:
        print(f'  boulder ({b["x"]:.2f}, {b["y"]:.2f}) {200 * b["r"]:.0f} cm [{b["zone"]}]')


if __name__ == '__main__':
    main()
