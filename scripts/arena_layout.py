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
and everything follows. The schematic obstacles below were read off the
drawing and stretched zone by zone onto the printed widths, so they keep
their place relative to the zone they are drawn in.

The obstacle placements are illustrative ("the exact location of rocks and
craters may not be the same during the actual competition runs"), so
SCHEMATIC_* below is one representative layout, and gen_competition.py
--seed N draws fresh ones.
"""

import math

ARENA_X, ARENA_Y = 9.0, 5.0
WORLD_OFFSET = (-ARENA_X / 2, -ARENA_Y / 2)
EXCAVATION_X0 = 7.5                      # printed "1.5m" excavation strip

# (xmin, xmax, ymin, ymax), arena m
START = (0.0, 2.0, 3.0, 5.0)
CONSTRUCTION = (0.0, 2.0, 0.0, 1.5)
OBSTACLE = (0.0, EXCAVATION_X0, 0.0, 5.0)   # minus START and CONSTRUCTION
EXCAVATION = (EXCAVATION_X0, 9.0, 0.0, 5.0)
BERM_CENTRE = (1.0, ARENA_Y - 4.25)
BERM_SIZE = (1.25, 0.9)                  # the target box; "berm volume outside
                                         # the target area will not be counted"
BERM_TARGET = (BERM_CENTRE[0] - BERM_SIZE[0] / 2, BERM_CENTRE[0] + BERM_SIZE[0] / 2,
               BERM_CENTRE[1] - BERM_SIZE[1] / 2, BERM_CENTRE[1] + BERM_SIZE[1] / 2)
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
