#!/usr/bin/env python3
"""
Build the competition replica: worlds/competition.sdf and its heightmap
models/arena_terrain/materials/textures/terrain_competition.png, from the
layout in arena_layout.py.

    python3 scripts/gen_competition.py              # the schematic's layout
    python3 scripts/gen_competition.py --seed 7     # a fresh obstacle-zone draw
    colcon build --packages-select cac_sim          # worlds/ is installed, not linked
    ros2 launch cac_sim sim.launch.py world:=competition x:=-3.5 y:=1.5 yaw:=0 route_markers:=false

The world keeps the name cac_arena, so every /world/cac_arena/... topic and
service the scripts use works unchanged; only the file differs.

What is copied from worlds/cac_arena.sdf: everything above the terrain
(physics, plugins, scene, light) and the ArUco marker model. Read that file's
header note first: there are deliberately NO WALLS, because the rulebook
forbids using them, and a simulated wall is the easiest thing in the scene for
SLAM to lock onto by accident. The arena boundary and the zones are drawn as
flat painted strips (visual only, 2 cm proud of grade) so you can see them in
the GUI; zones:=false at launch is not needed, they have no collision, but the
camera does see them, and the real sand will have no such lines.
"""

import argparse
import math
import os
import re

import numpy as np
try:
    from PIL import Image
except ImportError:     # the real rover imports this file for the arena constants only
    Image = None

import arena_layout as A
import gen_terrain

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
GRADE = gen_terrain.BASE_LEVEL

# Gazebo's heightmap puts image row 0 at the arena's FAR (+y) edge, i.e. the
# image is a map seen from above with north up. gen_terrain carves in a grid
# whose row index grows with y, so the rows are flipped on the way out.
# Verified with probe spheres on the built world (2026-10-16).
FLIP_ROWS = True

# MARKER CLEARANCE. Plates stand up to 0.60 m above grade, the height the lift
# arms sweep through as they rise. In the 2026 layout marker 2's plate overlapped
# the right lift arm (y +-0.33 off the centreline) of a rover spawned in the
# middle of the start zone facing east, and raising the arm levered the rover
# 36 deg onto its nose (2026-10-16). Keep plates >= 0.15 m outside the arm's
# lane from the default spawn, arena (1.0, 4.0) facing east.
#
# marker id -> (arena x, y, yaw the tag faces). 2027 rulebook "Beacon and Marker
# Placement": any number of markers, but ONLY in the starting zone or on the
# wall attached to it; within 60 cm of height; at most 25 x 25 cm each; one
# tag per marker. The starting zone is x 0..2, y 3..5, so its walls are the west
# (x = 0) and north (y = 5) ones, and the inner-edge plates stand at 1.95 / 3.05,
# INSIDE the zone, never in the obstacle zone.
# Placed (and measured on the day) from the start zone's top-left corner, like the
# berm, so they follow CAC_ARENA's width: 1.00 m and 1.95 m down from the north wall.
#
# 2026-12-21 the organisers narrowed it: "beacons and markers are strictly restricted to
# the wall attached to the Starting Zone", and no tag on a marker's back. So tag 1's old
# stand on the zone's south edge is out. CAC_TAG_LAYOUT picks the set (sim world,
# localizer, calibrate.py and the rover all read it through this module):
#   wall    (default) 0 on the west wall as before; 1 on the NORTH wall, 1.00 m east
#           of the corner, facing south. Two walls: a two-tag fix still pins yaw.
#   west    0 alone.
#   west2   0 and 1 both on the west wall, 0.50 / 1.50 m down from the corner.
#   legacy  the 2026-12-14 pair (tag 1 on a stand at the zone's south edge): NOT allowed.
TAG_LAYOUTS = {
    'wall': [(0, 0.04, A.ARENA_Y - 1.00, 0.0),             # west wall, facing east
             (1, 1.00, A.ARENA_Y - 0.04, -math.pi / 2)],   # north wall, facing south
    'west': [(0, 0.04, A.ARENA_Y - 1.00, 0.0)],
    'west2': [(0, 0.04, A.ARENA_Y - 0.50, 0.0),
              (1, 0.04, A.ARENA_Y - 1.50, 0.0)],
    'legacy': [(0, 0.04, A.ARENA_Y - 1.00, 0.0),
               (1, 1.00, A.ARENA_Y - 1.95, math.pi / 2)],  # south edge of the start zone, facing in
}
TAG_LAYOUT = os.environ.get('CAC_TAG_LAYOUT', 'wall')
if TAG_LAYOUT not in TAG_LAYOUTS:
    raise ValueError(f'CAC_TAG_LAYOUT must be one of {sorted(TAG_LAYOUTS)}, not {TAG_LAYOUT!r}')
MARKERS = TAG_LAYOUTS[TAG_LAYOUT]
# TWO tags (2026-12-14, the team's choice; the rulebook allows up to 4). These two
# because the camera actually sees them: over 7 runs' ground-truth traces (1 Hz),
# tag 0 was in view and facing the camera 261 s, tag 1 209 s, BOTH at once 146 s
# (a two-tag fix pins yaw: they are on different walls); the dropped ones were
# 2 (1.95, 4.75, facing west) 16 s and 3 (1.95, 3.05, facing SE) 99 s.
# Tag family: CAC_TAG_FAMILY=aruco (DICT_4X4_50, default) or apriltag (tag36h11),
# the same for the world and marker_localizer (launch arg tag_family sets it).
TAG_FAMILY = os.environ.get('CAC_TAG_FAMILY', 'aruco')
if TAG_FAMILY not in ('aruco', 'apriltag'):
    raise ValueError(f"CAC_TAG_FAMILY must be aruco or apriltag, not {TAG_FAMILY!r}")
# Plate side and top height above grade. The source model in cac_arena.sdf is
# 0.40 m square with its top 0.60 m up; 0.40 m breaks the 2027 25 x 25 cm limit.
MARKER_SIDE = 0.25
# Plate top above grade, m (CAC_TAG_TOP; launch arg tag_top:=). 0.45 since 2026-12-19,
# when the camera came down to 0.60 m / 15 deg for the 0.75 m height rule: the plate
# (0.20..0.45, centre 0.325) then sits on the optical axis 1 m out (axis 0.33 m up)
# and within ~8 deg of it out to 4 m. At 0.60 its top was level with the lens, 15 deg
# above the axis, and the close start-zone views clipped it. The rulebook caps the
# top at 0.60. MEASURE the real mount: the localizer's geometry check uses this.
MARKER_TOP = float(os.environ.get('CAC_TAG_TOP', '0.45'))
if not MARKER_SIDE <= MARKER_TOP <= 0.60:
    raise ValueError(f'CAC_TAG_TOP {MARKER_TOP}: the plate top must be {MARKER_SIDE}..0.60 m above grade')


TERRAIN_PNG = os.path.join(PKG, 'models', 'arena_terrain', 'materials', 'textures',
                           'terrain_competition.png')


def heightmap(craters, seed, path=TERRAIN_PNG):
    h, _ = gen_terrain.build_terrain(seed, craters_fixed=craters)
    peak = float(h.max())
    g = np.round(h / peak * 255.0).astype(np.uint8)
    if FLIP_ROWS:
        g = np.flipud(g)
    Image.fromarray(g, mode='L').save(path)
    return peak


def strip(name, x0, y0, x1, y1, rgb, w=0.04):
    """A flat painted line from (x0, y0) to (x1, y1), arena frame."""
    (wx0, wy0), (wx1, wy1) = A.to_world(x0, y0), A.to_world(x1, y1)
    L = math.hypot(wx1 - wx0, wy1 - wy0)
    yaw = math.atan2(wy1 - wy0, wx1 - wx0)
    r, g, b = rgb
    return f"""
        <visual name="{name}">
          <pose>{(wx0 + wx1) / 2:.3f} {(wy0 + wy1) / 2:.3f} {GRADE + 0.02:.3f} 0 0 {yaw:.4f}</pose>
          <geometry><box><size>{L:.3f} {w} 0.004</size></box></geometry>
          <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>
            <emissive>{r * 0.4:.2f} {g * 0.4:.2f} {b * 0.4:.2f} 1</emissive></material>
          <cast_shadows>false</cast_shadows>
        </visual>"""


def rect(name, box, rgb, w=0.04):
    x0, x1, y0, y1 = box
    return (strip(f'{name}_s', x0, y0, x1, y0, rgb, w) + strip(f'{name}_n', x0, y1, x1, y1, rgb, w)
            + strip(f'{name}_w', x0, y0, x0, y1, rgb, w) + strip(f'{name}_e', x1, y0, x1, y1, rgb, w))


def zones_model():
    v = rect('arena', (0, A.ARENA_X, 0, A.ARENA_Y), (0.15, 0.15, 0.15), 0.06)
    v += rect('start', A.START, (0.3, 0.85, 0.2))
    v += strip('divider', A.EXCAVATION_X0, 0, A.EXCAVATION_X0, A.ARENA_Y, (0.1, 0.1, 0.1))
    c = A.CONSTRUCTION
    v += strip('constr_n', c[0], c[3], c[1], c[3], (0.1, 0.1, 0.1))
    v += strip('constr_e', c[1], c[2], c[1], c[3], (0.1, 0.1, 0.1))
    v += rect('berm_target', A.BERM_TARGET, (0.9, 0.15, 0.15))
    bx, by = A.BERM_CENTRE
    bw, bd = A.BERM_NOMINAL
    v += rect('berm', (bx - bw / 2, bx + bw / 2, by - bd / 2, by + bd / 2), (0.2, 0.8, 0.3), 0.03)
    return f"""
    <!-- Zone markings, VISUAL ONLY: no collision, nothing physical. Arena
         outline dark, starting zone green, construction zone and
         excavation divider black, berm target
         red, nominal berm green. Generated by scripts/gen_competition.py. -->
    <model name="zone_markings">
      <static>true</static>
      <link name="link">{v}
      </link>
    </model>
"""


def single_sided(marker, plate_z):
    """The tag on the plate's +X face only, like a print on a board.

    A <box> visual with an albedo map shows the texture on all six faces, and on
    the back face it reads un-mirrored, so the camera decoded the same ID from
    behind and PnP put the rover on the wrong side of the tag: the pose rotated
    180 deg about it (2026-12-10: marker 3, which faces out over the field, seen
    from the start zone behind it re-anchored four of six variant runs 180 deg
    about (1.95, 3.05)). The plate becomes plain white and a 2 mm tag face sits
    just proud of its front; from behind, the white plate hides it."""
    vis = re.search(r'        <visual name="plate_visual">.*?</visual>\n', marker, re.S).group(0)
    tex = re.search(r'model://markers/materials/textures/aruco_\d+\.png', vis).group(0)
    plain = re.sub(r'\s*<pbr>.*?</pbr>', '', vis, flags=re.S)
    tag = (vis.replace('plate_visual', 'tag_visual')
              .replace(f'<pose>0 0 {plate_z:.4f} 0 0 0</pose>', f'<pose>0.0110 0 {plate_z:.4f} 0 0 0</pose>')
              .replace(f'<size>0.02 {MARKER_SIDE} {MARKER_SIDE}</size>',
                       f'<size>0.002 {MARKER_SIDE} {MARKER_SIDE}</size>'))
    assert tex in tag and 'tag_visual' in tag and '0.0110 0' in tag and '<size>0.002 ' in tag
    return marker.replace(vis, plain + tag)


def boulder(i, x, y, r, rng):
    wx, wy = A.to_world(x, y)
    # "random heights": sunk by a random fraction, so some stand proud and
    # some barely break the surface.
    z = GRADE + r * rng.uniform(0.15, 0.6)
    s = rng.uniform(0.32, 0.44)
    return f"""
    <model name="boulder_{i}">
      <static>true</static>
      <pose>{wx:.3f} {wy:.3f} {z:.3f} {rng.uniform(0, 1):.2f} {rng.uniform(0, 1):.2f} {rng.uniform(0, 3):.2f}</pose>
      <link name="link">
        <collision name="collision">
          <geometry><sphere><radius>{r:.3f}</radius></sphere></geometry>
        </collision>
        <visual name="visual">
          <geometry><sphere><radius>{r:.3f}</radius></sphere></geometry>
          <material><ambient>{s - 0.1:.2f} {s - 0.12:.2f} {s - 0.14:.2f} 1</ambient>
            <diffuse>{s:.2f} {s - 0.03:.2f} {s - 0.06:.2f} 1</diffuse></material>
        </visual>
      </link>
    </model>
"""


def build_world(craters, boulders, seed, png_path=TERRAIN_PNG, png_uri=None):
    """The world SDF (string) for a layout, writing its heightmap to png_path.
    png_uri: what the SDF calls the heightmap; default the installed model://
    texture, an absolute file path for a per-run variant (scripts/arena_variants.py)."""
    peak = heightmap(craters, seed or 0, png_path)

    src = open(os.path.join(PKG, 'worlds', 'cac_arena.sdf')).read()
    header = src[:src.index('    <!-- =====================================================================\n         Terrain:')]
    header = header.replace('Caterpillar Autonomy Challenge 2026 arena, for Gazebo Harmonic.',
                            'COMPETITION REPLICA of the Caterpillar Autonomy Challenge 2027 arena,\n'
                            '  GENERATED by scripts/gen_competition.py from arena_layout.py: edit those,\n'
                            '  not this file. Base header copied from worlds/cac_arena.sdf.')
    # 2 ms step: the cube contacts are solved on one core, and at 1 ms the
    # mission ran at RTF 0.07 with a load aboard. Measured 2026-10-17 with 69
    # cubes: RTF 0.44 at 1 ms, 0.74-0.86 at 2 ms, and a full mission dug, poured
    # and unloaded the same. 4 ms is faster but the joint PID gains were tuned at
    # 1 ms, and one 4 ms sample sagged to 0.45.
    header = header.replace('<physics name="1ms" type="ignored">\n      <max_step_size>0.001</max_step_size>',
                            '<physics name="2ms" type="ignored">\n      <max_step_size>0.002</max_step_size>')
    terrain = re.search(r'    <model name="arena_terrain">.*?\n    </model>\n', src, re.S).group(0)
    terrain = terrain.replace('model://arena_terrain/materials/textures/terrain.png',
                              png_uri or 'model://arena_terrain/materials/textures/terrain_competition.png')
    terrain = re.sub(r'<size>9 5 [0-9.]+</size>', f'<size>9 5 {peak:.4f}</size>', terrain)
    # The 2027 arena has no central support column, so it is not copied.
    marker = re.search(r'    <model name="marker_0">.*?\n    </model>\n', src, re.S).group(0)
    plate_z = GRADE + MARKER_TOP - MARKER_SIDE / 2
    assert marker.count('<size>0.02 0.4 0.4</size>') == 2 and marker.count('<pose>0 0 0.7500 0 0 0</pose>') == 2
    marker = marker.replace('<size>0.02 0.4 0.4</size>', f'<size>0.02 {MARKER_SIDE} {MARKER_SIDE}</size>')
    marker = marker.replace('<pose>0 0 0.7500 0 0 0</pose>', f'<pose>0 0 {plate_z:.4f} 0 0 0</pose>')
    marker = single_sided(marker, plate_z)

    import random
    rng = random.Random(seed or 0)
    out = [header, terrain]
    out += [boulder(i + 1, *b, rng) for i, b in enumerate(boulders)]
    for mid, x, y, yaw in MARKERS:
        wx, wy = A.to_world(x, y)
        m = marker.replace('marker_0', f'marker_{mid}').replace('aruco_0.png', f'{TAG_FAMILY}_{mid}.png')
        m = re.sub(r'<pose>[-0-9.]+ [-0-9.]+ 0 0 0 [-0-9.]+</pose>',
                   f'<pose>{wx:.3f} {wy:.3f} 0 0 0 {yaw:.4f}</pose>', m, count=1)
        out.append(m)
    out.append(zones_model())
    out.append('  </world>\n</sdf>\n')
    return ''.join(out), peak


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=None,
                    help='draw a random obstacle-zone layout; omit for the schematic')
    args = ap.parse_args()

    if args.seed is None:
        craters, boulders = A.SCHEMATIC_CRATERS, A.SCHEMATIC_BOULDERS
    else:
        craters, boulders = A.random_layout(args.seed)
    sdf, peak = build_world(craters, boulders, args.seed)
    path = os.path.join(PKG, 'worlds', 'competition.sdf')
    open(path, 'w').write(sdf)

    print(f'wrote {path}')
    print(f'heightmap peak {peak:.4f} m; layout: {"schematic" if args.seed is None else f"seed {args.seed}"}')
    for c in craters:
        print(f'  crater  arena ({c[0]:.2f}, {c[1]:.2f})  {2 * c[2] * 100:.0f} cm wide, '
              f'{c[3] * 100:.0f} cm deep   [{A.zone_of(c[0], c[1])}]')
    for b in boulders:
        print(f'  boulder arena ({b[0]:.2f}, {b[1]:.2f})  {2 * b[2] * 100:.0f} cm   [{A.zone_of(b[0], b[1])}]')


if __name__ == '__main__':
    main()
