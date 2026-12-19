#!/usr/bin/env python3
"""
The Caterpillar Autonomy Challenge 2027 arena, as drawn in the rulebook
(~/Downloads/"CAC 2027 PS Updated.pdf", arena diagram on page 2): the one
place its zones and obstacles are written down. Until 2026-12-07 this module
held the 2026 arena, which had the construction zone inside the excavation
zone at the far end and a central support column; both are gone.

ARENA FRAME vs WORLD FRAME. (0, 0) is the arena's SOUTH-WEST corner (the
diagram's bottom-left), X along the 9 m length, Y across the 5 m width, north
up as the diagram is drawn. The Gazebo world is CENTRED on the origin (see the
note on arena_terrain's pose in worlds/cac_arena.sdf for why it cannot be
cornered), so

    world = arena - (4.5, 2.5)

Everything in this module is in ARENA coordinates; convert with to_world() at
the edge. NOTE the rulebook's own berm coordinates are measured differently:
X (1 m) right and Y (4.25 m) DOWN from the starting zone's top-left corner,
which is the arena's north-west corner (0, 5). So its (X, Y) is our
(X, 5 - Y).

Zones, from the diagram's printed dimensions:

  starting zone   x 0..2,    y 3..5     top-left, "2 m"; no rocks or craters
  construction    x 0..2,    y 0..1.5   bottom-left, "2m" wide, "1.5 m" deep
  obstacle zone   x 0..7.5,  y 0..5     less start and construction, so it
                                        includes the 1.5 m band between them;
                                        printed "5.5m" (from x = 2)
  excavation zone x 7.5..9,  y 0..5     printed "1.5m"; the only place sand may
                                        be dug and rocks moved / craters filled
  berm target     1.25 x 0.9 centred (1.0, 0.75)   rulebook X 1 m, Y 4.25 m;
                  "exact accurate coordinates will be provided on the day"

THE DRAWING DOES NOT MATCH ITS OWN LABELS. Measured off the 1024 px image the
zones are about 2.3 / 3.6 / 3.1 m along x (start / obstacle / excavation),
the construction zone about 2.7 x 1.7 m, while the labels say 2 / 5.5 / 1.5
and 2 x 1.5, and the labels sum to the 9 m arena. As in the 2026 schematic,
the print wins here; if the organisers say otherwise, change EXCAVATION_X0
and everything follows.

ON THE DAY (CAC management, 2026-12-14: "we'll give the coordinates of the berm
construction zone relative to the corner of the starting zone; estimate the
rest from the arena dimensions"). Two environment variables, both optional,
read once at import, so every node agrees (the launch files set them from
their berm:= and arena:= arguments):

    CAC_BERM="X,Y"    berm target centre in the RULEBOOK's convention: X m
                      right and Y m DOWN from the starting zone's top-left
                      corner. Default 1,4.25 (the diagram).
    CAC_ARENA="L,W"   the measured arena length (along the long axis) and
                      width. Default 9,5. Moves the far zones, the walls'
                      keep-out band and the start zone's top edge.

Everything else is derived from the printed sizes, anchored where the
diagram anchors it: start zone 2 x 2 m in the top-left corner, construction
zone 2 x 1.5 m in the bottom-left, excavation zone the last 1.5 m. If the
berm target given on the day does not sit inside that construction zone, the
zone is grown to cover it (with a warning): the given coordinate wins over a
guessed zone. `python3 scripts/arena_layout.py` prints the result. The schematic obstacles below were read off the
drawing and stretched zone by zone onto the printed widths, so they keep
their place relative to the zone they are drawn in.

The obstacle placements are illustrative ("the exact location of rocks and
craters may not be the same during the actual competition runs"), so
SCHEMATIC_* below is one representative layout, and gen_competition.py
--seed N draws fresh ones.
"""

import math
import os
import sys


def _pair(name, default):
    v = os.environ.get(name, '').strip()
    if not v:
        return default
    try:
        a, b = (float(t) for t in v.replace(' ', '').split(','))
    except ValueError:
        raise ValueError(f'{name} must be "a,b" in metres, not {v!r}') from None
    return a, b


# the sim worlds are built 9 x 5 and centred on the origin, whatever CAC_ARENA says
WORLD_OFFSET = (-9.0 / 2, -5.0 / 2)
ARENA_X, ARENA_Y = _pair('CAC_ARENA', (9.0, 5.0))
if not (6.0 <= ARENA_X <= 12.0 and 3.5 <= ARENA_Y <= 7.0):
    raise ValueError(f'CAC_ARENA {ARENA_X} x {ARENA_Y} m is not a plausible arena (9 x 5 nominal)')

START_SIZE = (2.0, 2.0)                  # printed "2 m", top-left
CONSTRUCTION_SIZE = (2.0, 1.5)           # printed "2m" x "1.5 m", bottom-left
EXCAVATION_DEPTH = 1.5                   # printed "1.5m", the far end
EXCAVATION_X0 = ARENA_X - EXCAVATION_DEPTH

# the berm target, given relative to the starting zone's top-left corner
# (arena (0, ARENA_Y)): X right, Y down
BERM_RULEBOOK = _pair('CAC_BERM', (1.0, 4.25))
BERM_CENTRE = (BERM_RULEBOOK[0], ARENA_Y - BERM_RULEBOOK[1])
BERM_SIZE = (1.25, 0.9)                  # the target box; "berm volume outside
                                         # the target area will not be counted"
BERM_TARGET = (BERM_CENTRE[0] - BERM_SIZE[0] / 2, BERM_CENTRE[0] + BERM_SIZE[0] / 2,
               BERM_CENTRE[1] - BERM_SIZE[1] / 2, BERM_CENTRE[1] + BERM_SIZE[1] / 2)
if not (0 < BERM_CENTRE[0] < ARENA_X and 0 < BERM_CENTRE[1] < ARENA_Y):
    raise ValueError(f'CAC_BERM {BERM_RULEBOOK} puts the berm at arena {BERM_CENTRE}, outside '
                     f'the {ARENA_X} x {ARENA_Y} m arena: X is right, Y is DOWN from the '
                     'starting zone\'s top-left corner')

# (xmin, xmax, ymin, ymax), arena m
START = (0.0, START_SIZE[0], ARENA_Y - START_SIZE[1], ARENA_Y)
CONSTRUCTION = (0.0, CONSTRUCTION_SIZE[0], 0.0, CONSTRUCTION_SIZE[1])
_grown = (min(CONSTRUCTION[0], BERM_TARGET[0]), max(CONSTRUCTION[1], BERM_TARGET[1]),
          min(CONSTRUCTION[2], BERM_TARGET[2]), max(CONSTRUCTION[3], BERM_TARGET[3]))
if _grown != CONSTRUCTION:
    print(f'arena_layout: berm target {BERM_TARGET} is not inside the guessed construction '
          f'zone {CONSTRUCTION}; growing the zone to {_grown}', file=sys.stderr)
    CONSTRUCTION = tuple(max(0.0, v) if i % 2 == 0 else v for i, v in enumerate(_grown))
if CONSTRUCTION[3] > START[2] - 0.5 or BERM_TARGET[1] > EXCAVATION_X0:
    print('arena_layout: WARNING the berm target is not in the bottom-left corner the '
          'diagram shows; the carry route (west along the berm strip) assumes it is. '
          'Check the berm coordinates and their convention.', file=sys.stderr)
OBSTACLE = (0.0, EXCAVATION_X0, 0.0, ARENA_Y)   # minus START and CONSTRUCTION
EXCAVATION = (EXCAVATION_X0, ARENA_X, 0.0, ARENA_Y)
# The green oval inside the target has no printed size; this is the 2026
# berm/target ratio applied to the new target, for the painted outline only.
BERM_NOMINAL = (1.05, 0.70)

# Craters: (x, y, radius, depth). Rulebook: "up to 40-50 cm width".
SCHEMATIC_CRATERS = [
    (4.90, 4.53, 0.25, 0.22),            # the one labelled "50cm crater"
    (4.77, 2.14, 0.24, 0.20),
    (8.73, 2.26, 0.24, 0.18),            # excavation zone, east wall
]
# Boulders: (x, y, radius). Rulebook: 30-40 cm across, varying heights.
SCHEMATIC_BOULDERS = [
    (2.75, 4.22, 0.15),                  # the one labelled "30cm rock"
    (6.86, 4.53, 0.17),
    (0.36, 2.32, 0.17),                  # in the band between start and construction
    (6.45, 1.53, 0.18),
    (4.02, 1.05, 0.17),
    (3.28, 0.59, 0.16),
    # excavation zone
    (8.05, 4.03, 0.17),
    (8.80, 4.42, 0.15),
    (8.00, 0.53, 0.16),
]


def to_world(x, y):
    return x + WORLD_OFFSET[0], y + WORLD_OFFSET[1]


def to_arena(x, y):
    return x - WORLD_OFFSET[0], y - WORLD_OFFSET[1]


def inside(box, x, y, margin=0.0):
    return (box[0] + margin <= x <= box[1] - margin
            and box[2] + margin <= y <= box[3] - margin)


def zone_of(x, y):
    """Which zone an arena point is in, by the rulebook's precedence."""
    if inside(START, x, y):
        return 'start'
    if inside(CONSTRUCTION, x, y):
        return 'construction'
    if inside(EXCAVATION, x, y):
        return 'excavation'
    if inside(OBSTACLE, x, y):
        return 'obstacle'
    return 'outside'


def random_layout(seed, n_boulders=5, n_craters=3):
    """A fresh obstacle-zone layout, the way the judges draw one: at least three
    of each, none in the starting zone (the diagram: "no rocks or craters in the
    Starting Zone") and none in the construction zone, kept apart so the field
    stays passable for a 0.86 m-wide rover (a gap under that would make the run
    unwinnable, not harder). Excavation-zone obstacles are kept as in the
    schematic."""
    import random
    rng = random.Random(seed)
    placed = []
    craters, boulders = [], []

    def free(x, y, r, gap=0.95):
        if inside(START, x, y, -r - 0.3) or inside(CONSTRUCTION, x, y, -r - 0.3):
            return False
        return all(math.hypot(x - ox, y - oy) > r + orr + gap for ox, oy, orr in placed)

    for kind, n in (('crater', n_craters), ('boulder', n_boulders)):
        for _ in range(n):
            for _attempt in range(500):
                x, y = rng.uniform(0.4, EXCAVATION_X0 - 0.3), rng.uniform(0.4, 4.6)
                r = rng.uniform(0.20, 0.25) if kind == 'crater' else rng.uniform(0.15, 0.20)
                if free(x, y, r * (1.35 if kind == 'crater' else 1.0)):
                    placed.append((x, y, r))
                    if kind == 'crater':
                        craters.append((x, y, r, rng.uniform(0.15, 0.25)))
                    else:
                        boulders.append((x, y, r))
                    break
    exc_b = [b for b in SCHEMATIC_BOULDERS if b[0] > OBSTACLE[1]]
    exc_c = [c for c in SCHEMATIC_CRATERS if c[0] > OBSTACLE[1]]
    return craters + exc_c, boulders + exc_b


def describe():
    """The layout in both conventions, for a check before a run."""
    rows = [f'arena            {ARENA_X:.2f} x {ARENA_Y:.2f} m   (arena frame: origin SW corner, '
            'x east along the length, y north)',
            f'berm (rulebook)  X {BERM_RULEBOOK[0]:.2f} right, Y {BERM_RULEBOOK[1]:.2f} down '
            'from the start zone top-left corner',
            f'berm centre      arena ({BERM_CENTRE[0]:.2f}, {BERM_CENTRE[1]:.2f})   '
            f'world ({to_world(*BERM_CENTRE)[0]:.2f}, {to_world(*BERM_CENTRE)[1]:.2f})']
    for name, b in (('berm target', BERM_TARGET), ('start', START), ('construction', CONSTRUCTION),
                    ('obstacle', OBSTACLE), ('excavation', EXCAVATION)):
        rows.append(f'{name:<16} x {b[0]:5.2f} .. {b[1]:5.2f}   y {b[2]:5.2f} .. {b[3]:5.2f}')
    return '\n'.join(rows)


if __name__ == '__main__':
    print(describe())
