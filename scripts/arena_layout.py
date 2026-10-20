#!/usr/bin/env python3
"""
The Caterpillar Autonomy Challenge 2026 arena, as drawn in the rulebook's
"Arena Schematic": the one place its zones and obstacles are written down.

ARENA FRAME vs WORLD FRAME. The rulebook puts (0, 0) at the corner of the
starting zone, X along the 9 m length and Y across the 5 m width. The Gazebo
world is CENTRED on the origin (see the note on arena_terrain's pose in
worlds/cac_arena.sdf for why it cannot be cornered), so

    world = arena - (4.5, 2.5)

Everything in this module is in ARENA coordinates, because that is what the
schematic and the judges speak; convert with to_world() at the edge.

Read off the schematic at 300 dpi (190.6 px/m across, 154 px/m up), then
rounded where a printed dimension disagrees with the drawing:

  starting zone   x 0..2,   y 0..2       green dashed box, "2 m"
  obstacle zone   x 0..4.5, y 0..5       less the starting zone; the dashed
                                         divider sits at 4.51 m
  excavation zone x 4.5..9, y 0..5       less the construction zone
  construction    x 6.4..9, y 3.0..5     printed "2.6 m" wide, "2.0 m" deep
                                         (drawn 2.2 deep; the print wins)
  berm target     1.5 x 0.9 centred (7.7, 4.2)   rulebook TABLE. The figure's
                  own caption says 1.9 x 1.03 target / 1.7 x 0.83 berm, which
                  is an older edition; the table is the normative one.

The schematic's obstacle placements are illustrative ("randomly selected
before the start of the competition"), so SCHEMATIC_* below is one
representative layout, and gen_competition.py --seed N draws fresh ones.
The four excavation-zone rocks were nudged off the dig lane and the travel
route; the rules let a robot move rocks there anyway.
"""

import math

ARENA_X, ARENA_Y = 9.0, 5.0
WORLD_OFFSET = (-ARENA_X / 2, -ARENA_Y / 2)

# (xmin, xmax, ymin, ymax), arena m
START = (0.0, 2.0, 0.0, 2.0)
OBSTACLE = (0.0, 4.5, 0.0, 5.0)          # minus START
EXCAVATION = (4.5, 9.0, 0.0, 5.0)        # minus CONSTRUCTION
CONSTRUCTION = (6.4, 9.0, 3.0, 5.0)
BERM_CENTRE = (7.7, 4.2)
BERM_TARGET = (BERM_CENTRE[0] - 0.75, BERM_CENTRE[0] + 0.75,
               BERM_CENTRE[1] - 0.45, BERM_CENTRE[1] + 0.45)
BERM_NOMINAL = (1.3, 0.7)                # the berm itself, inside the target
COLUMN = (4.5, 2.5, 0.13)                # central support structure, r

# Craters: (x, y, radius, depth). Rulebook: no wider or deeper than 40-50 cm.
SCHEMATIC_CRATERS = [
    (1.01, 3.91, 0.25, 0.22),            # the one labelled "50cm crater"
    (3.97, 2.16, 0.24, 0.20),
    (8.64, 0.40, 0.24, 0.18),            # excavation zone, bottom-right corner
]
# Boulders: (x, y, radius). Rulebook: 30-40 cm across, random heights.
SCHEMATIC_BOULDERS = [
    (1.45, 3.10, 0.15),                  # the one labelled "30cm rock"
    (2.62, 4.34, 0.18),
    (3.97, 4.60, 0.17),
    (4.09, 1.20, 0.18),
    (3.32, 0.47, 0.16),
    # excavation zone
    (5.50, 4.55, 0.17),
    (6.00, 2.20, 0.18),
    (5.40, 0.60, 0.16),
    (8.75, 2.45, 0.15),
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
    if inside(OBSTACLE, x, y):
        return 'obstacle'
    if inside(EXCAVATION, x, y):
        return 'excavation'
    return 'outside'


def random_layout(seed, n_boulders=5, n_craters=3):
    """A fresh obstacle-zone layout, the way the judges draw one: at least three
    of each, none in the starting zone, kept apart so the field stays passable
    for a 0.86 m-wide rover (a gap under that would make the run unwinnable,
    not harder). Excavation-zone obstacles are kept as in the schematic."""
    import random
    rng = random.Random(seed)
    placed = [COLUMN]
    craters, boulders = [], []

    def free(x, y, r, gap=0.95):
        if inside(START, x, y, -r - 0.3):
            return False
        return all(math.hypot(x - ox, y - oy) > r + orr + gap for ox, oy, orr in placed)

    for kind, n in (('crater', n_craters), ('boulder', n_boulders)):
        for _ in range(n):
            for _attempt in range(500):
                x, y = rng.uniform(0.5, 4.2), rng.uniform(0.4, 4.6)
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
