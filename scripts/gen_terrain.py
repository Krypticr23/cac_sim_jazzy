#!/usr/bin/env python3
"""
Generate the CAC 2026 arena heightmap for Gazebo Harmonic.

Gazebo heightmaps must be SQUARE and of size (2^n)+1. We generate 513x513 and
let the world file stretch it to 9 m x 5 m via the <size> tag.

Height encoding
---------------
Gazebo does NOT map grayscale 255 -> the SDF <size> Z. It normalises by the
BRIGHTEST PIXEL ACTUALLY PRESENT in the image (gz-common ImageHeightmap uses
img.MaxColor()), so grayscale v becomes v / max(v) * Z metres.

That bites whenever the terrain does not reach the top of its nominal range.
This arena peaks at 0.399 m out of a nominal 0.6 m range, i.e. grayscale 170,
so Gazebo was stretching every height by 255/170 = 1.5x: nominal grade landed
at 0.52 m instead of 0.35 m, which buried the boulders, the markers and the
rover's own spawn height under the sand.

The fix is to encode against the field's own maximum so that the brightest
pixel really is 255, and to write that same maximum into the SDF <size> Z.
This script prints the exact <size> line to paste into worlds/cac_arena.sdf;
it changes whenever the seed changes, so re-paste it on every regeneration.

Craters live only in the obstacle zone (rule: no craters in the starting zone,
and the excavation zone is where the robot digs). Boulders and the central
column are rigid bodies in the world file, not terrain.

Usage:
    python3 gen_terrain.py [--seed 0] [--out ../models/arena_terrain/materials/textures/terrain.png]
"""

import argparse
import os

import numpy as np
try:
    from PIL import Image
except ImportError:     # the real rover imports this file for the arena constants only
    Image = None

# ---- Arena geometry (metres) -------------------------------------------------
ARENA_X = 9.0          # length
ARENA_Y = 5.0          # width

#: World position of the arena's centre. The arena is CENTRED on the world origin,
#: so it spans x -4.5..4.5 and y -2.5..2.5. The heightmap image is still generated
#: in its own 0..ARENA_X image space -- a texture has no opinion about world
#: coordinates -- but anything this module reports about WHERE something is, such
#: as crater centres, is converted on the way out. gen_route_markers.py takes
#: crater keep-outs straight from build_terrain(), so if that conversion is missed
#: the clearance table silently checks the wrong places.
ARENA_CENTRE = (0.0, 0.0)


def image_to_world(ix, iy):
    """Image-space metres (0..ARENA_X, 0..ARENA_Y) to world metres."""
    return (ix - ARENA_X / 2 + ARENA_CENTRE[0],
            iy - ARENA_Y / 2 + ARENA_CENTRE[1])
Z_RANGE = 0.60         # total vertical range encoded by the heightmap
BASE_LEVEL = 0.35      # nominal sand grade, in metres, within Z_RANGE

# Obstacle zone extent along X. Adjust to match the official schematic once
# you have measured it; the rulebook figure is not fully dimensioned.
OBSTACLE_X_MIN = 2.0
OBSTACLE_X_MAX = 5.0

RES = 513              # (2^9)+1

# ---- Crater parameters (rulebook: no wider or deeper than 40-50 cm) ---------
N_CRATERS = 4
CRATER_RADIUS_RANGE = (0.20, 0.25)   # metres, so 40-50 cm across
CRATER_DEPTH_RANGE = (0.15, 0.25)    # metres below grade
RIM_HEIGHT_FRACTION = 0.18           # ejecta rim, as a fraction of depth


def metres_to_px(x_m, y_m):
    """Arena metres -> heightmap pixel indices."""
    col = int(round(x_m / ARENA_X * (RES - 1)))
    row = int(round(y_m / ARENA_Y * (RES - 1)))
    return np.clip(col, 0, RES - 1), np.clip(row, 0, RES - 1)


def build_terrain(seed=0, craters_fixed=None):
    """Heightmap and the crater list in WORLD coordinates. With craters_fixed,
    a list of (x, y, r, depth) in IMAGE space (which is the rulebook's arena
    frame, origin at the starting-zone corner), those craters are carved
    instead of random ones; the micro-relief still comes from the seed."""
    rng = np.random.default_rng(seed)

    # Coordinate grids in metres.
    xs = np.linspace(0.0, ARENA_X, RES)
    ys = np.linspace(0.0, ARENA_Y, RES)
    gx, gy = np.meshgrid(xs, ys)

    height = np.full((RES, RES), BASE_LEVEL, dtype=np.float64)

    # Sand micro-relief. Without this the terrain is a perfectly flat plane and
    # visual odometry looks far better in sim than it ever will on real sand.
    # Two octaves of smoothed noise, single-digit millimetres of amplitude.
    for wavelength, amplitude in ((0.45, 0.010), (0.12, 0.004)):
        noise = rng.normal(0.0, 1.0, (RES, RES))
        k = max(1, int(wavelength / ARENA_X * RES))
        kernel = np.ones(k) / k
        for axis in (0, 1):
            noise = np.apply_along_axis(
                lambda m: np.convolve(m, kernel, mode="same"), axis, noise
            )
        noise /= (np.abs(noise).max() + 1e-9)
        height += noise * amplitude

    # Craters, placed only inside the obstacle zone and kept off the edges.
    craters = list(craters_fixed) if craters_fixed is not None else []
    margin = 0.6
    for _ in range(0 if craters_fixed is not None else N_CRATERS):
        for _attempt in range(200):
            cx = rng.uniform(OBSTACLE_X_MIN + margin, OBSTACLE_X_MAX - margin)
            cy = rng.uniform(margin, ARENA_Y - margin)
            r = rng.uniform(*CRATER_RADIUS_RANGE)
            if all((cx - ox) ** 2 + (cy - oy) ** 2 > (r + orr + 0.35) ** 2
                   for ox, oy, orr, _ in craters):
                d = rng.uniform(*CRATER_DEPTH_RANGE)
                craters.append((cx, cy, r, d))
                break

    for cx, cy, r, depth in craters:
        dist = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)

        # Bowl: smooth paraboloid inside the radius.
        bowl = np.where(dist < r, -depth * (1.0 - (dist / r) ** 2), 0.0)

        # Ejecta rim: a short raised ring just outside the radius.
        rim_outer = r * 1.35
        in_rim = (dist >= r) & (dist < rim_outer)
        t = np.zeros_like(dist)
        t[in_rim] = (dist[in_rim] - r) / (rim_outer - r)
        rim = np.where(in_rim, depth * RIM_HEIGHT_FRACTION * np.sin(np.pi * (1.0 - t)), 0.0)

        height += bowl + rim

    height = np.clip(height, 0.0, Z_RANGE)
    # Craters are carved in IMAGE space above, because that is where the pixels
    # are, but they are reported in WORLD space, because that is what every
    # caller wants them for: gen_route_markers.py uses them as keep-outs for the
    # route legs. Converting here means no caller has to know the arena is
    # centred on the origin rather than cornered at it.
    craters_world = [image_to_world(cx, cy) + (r, d) for cx, cy, r, d in craters]
    return height, craters_world


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(
        here, "..", "models", "arena_terrain", "materials", "textures", "terrain.png"
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=default_out)
    args = ap.parse_args()

    height, craters = build_terrain(args.seed)

    # Normalise against the field's own peak, not the nominal Z_RANGE, so the
    # brightest pixel is exactly 255. See the "Height encoding" note above:
    # Gazebo rescales by whatever the brightest pixel happens to be, so any
    # headroom left at the top of the range silently inflates the whole map.
    sdf_z = float(height.max())
    grayscale = np.round(height / sdf_z * 255.0).astype(np.uint8)
    assert grayscale.max() == 255, f"peak pixel is {grayscale.max()}, not 255"

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(grayscale, mode="L").save(out_path)

    print(f"wrote {out_path}  ({RES}x{RES}, peak={sdf_z:.4f} m, grade={BASE_LEVEL} m)")
    print("\nPaste this into the <heightmap> blocks of worlds/cac_arena.sdf "
          "(BOTH the collision and the visual):")
    print(f"    <size>{ARENA_X:g} {ARENA_Y:g} {sdf_z:.4f}</size>")
    print(f"seed={args.seed}, {len(craters)} craters:")
    for cx, cy, r, d in craters:
        print(f"  centre=({cx:.2f}, {cy:.2f}) m  diameter={2*r*100:.0f} cm  depth={d*100:.0f} cm")
    print("\nRe-run with a different --seed before each test to avoid tuning "
          "your planner to one fixed obstacle layout.")


if __name__ == "__main__":
    main()
