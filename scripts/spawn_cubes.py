#!/usr/bin/env python3
"""
Spawn a pile of sand CUBES for the 2-DOF loader, each cube its own model.

    python3 scripts/spawn_cubes.py                    # after sim.launch.py is up
    python3 scripts/spawn_cubes.py --remove

The pile is a stepped mound, long across the rover's approach (y) and shallow
along it (x), so the loader can take several side-by-side bites out of it:
see loader_mission.py --lanes.

Every cube carries collide_bitmask 0x03: it collides with the terrain (0x01)
AND with the loader bucket (0x02), which itself passes through the terrain.
Separate models rather than links of one model for the reason spawn_sand.py
gives: a link has no settable or meaningful pose of its own.
"""

import argparse
import math
import concurrent.futures
import json
import os
import subprocess
import tempfile
import time

CUBE = """<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{name}">
    <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>
    <link name="link">
      <inertial>
        <mass>{mass:.4f}</mass>
        <inertia>
          <ixx>{i:.8f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{i:.8f}</iyy><iyz>0</iyz><izz>{i:.8f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{s} {s} {s}</size></box></geometry>
        <surface>
          <contact><collide_bitmask>0x03</collide_bitmask></contact>
          <friction><ode><mu>0.6</mu><mu2>0.6</mu2></ode></friction>
          <bounce><restitution_coefficient>0</restitution_coefficient></bounce>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><box><size>{s} {s} {s}</size></box></geometry>
        <material>
          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>
          <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""

GRADE = 0.356  # top of the pad below; the heightmap itself is 0.35 +-0.006 here

# WHY THE PILE SITS ON A PAD. A box resting on the heightmap is costly: ODE
# tests it against every terrain triangle it overlaps (a 10 cm cube covers ~60
# heightmap cells). Measured: 42 cubes on bare terrain, not even touching each
# other, ran at RTF 0.55, and 123 in a heap at 0.004. On a static box they are
# box-box contacts instead. The pad is a flat slab whose top sits just above the
# terrain ripple, under the pile and the loader's run-in, and it carries the
# terrain's bitmask 0x01 so the bucket passes through it exactly as it passes
# through the terrain.
PAD = """<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="sand_pad">
    <static>true</static>
    <pose>{x:.3f} {y:.3f} {z:.4f} 0 0 {yaw:.4f}</pose>
    <link name="link">
      <collision name="collision">
        <geometry><box><size>{sx:.3f} {sy:.3f} 0.1</size></box></geometry>
        <surface>
          <contact><collide_bitmask>0x01</collide_bitmask></contact>
          <friction><ode><mu>0.55</mu><mu2>0.55</mu2></ode></friction>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><box><size>{sx:.3f} {sy:.3f} 0.1</size></box></geometry>
        <material><ambient>0.72 0.62 0.45 1</ambient><diffuse>0.78 0.68 0.50 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
"""


def pile(cx, cy, size, cols, rows, layers, gap, base=GRADE):
    """(x, y, z) of each cube. Each layer up loses one row and one column, so
    the pile steps in like a heap, but every cube sits SQUARE on one below.
    Staggered into the hollows (each upper cube on four edges) looks more
    natural and froze DART outright: RTF 0.0016 for 123 cubes."""
    pitch = size + gap
    out = []
    for k in range(layers):
        nc, nr = cols - k, rows - k
        if nc <= 0 or nr <= 0:
            break
        for i in range(nr):
            for j in range(nc):
                out.append((cx + (i - (nr - 1) / 2 + k / 2) * pitch,
                            cy + (j - (nc - 1) / 2 + k / 2) * pitch,
                            base + size / 2 + 0.004 + k * (size + 0.002)))
    return out


def call(world, service, reqtype, req):
    return subprocess.run(
        ['gz', 'service', '-s', f'/world/{world}/{service}', '--reqtype', reqtype,
         '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', req],
        capture_output=True, text=True).stdout


def present_names(world):
    out = subprocess.run(['gz', 'topic', '-e', '-t', f'/world/{world}/pose/info',
                          '-n', '2', '--json-output'],
                         capture_output=True, text=True, timeout=20).stdout
    names = set()
    for line in out.splitlines():
        if line.strip().startswith('{'):
            names |= {e.get('name', '') for e in json.loads(line).get('pose', [])}
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    # -1.7 until 2026-10-16. The over-the-top loader reaches 1.27 m to the
    # bucket pivot against the old 0.89, so at -1.7 the rover had to stand so
    # far back that it could not reverse out to change lanes without its tail
    # in the west wall. At -1.1 the pile sits at the edge of the obstacle field;
    # the pad below covers the crater mouths near it (crater_2 -1.08,+0.83 and
    # part of crater_1). Bench position, not a competition layout.
    ap.add_argument('--at', nargs=2, type=float, default=[-1.1, -0.1],
                    help='pile centre, world m; keep loader_mission.py --pile in step')
    ap.add_argument('--size', type=float, default=0.10)
    ap.add_argument('--cols', type=int, default=15, help='cubes across (y)')
    ap.add_argument('--rows', type=int, default=3, help='cubes deep (x)')
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--benches', type=int, default=1,
                    help='copies of the pile in a row along x (the dig direction), '
                         'each --rows deep; see BENCHES')
    ap.add_argument('--bench-gap', type=float, default=0.15,
                    help='clear gap between benches, m')
    ap.add_argument('--gap', type=float, default=0.006)
    ap.add_argument('--mass', type=float, default=0.3,
                    help='per cube, kg. Light on purpose: real density at 10 cm '
                         'is 1.6 kg and a full bucket would then tip the rover.')
    ap.add_argument('--pad', nargs=4, type=float, default=[-1.6, -0.1, 2.0, 2.2],
                    metavar=('X', 'Y', 'SX', 'SY'),
                    help='flat slab under the pile and the run-in; SX 0 for none')
    ap.add_argument('--yaw', type=float, default=0.0,
                    help='turn the pile about its centre, rad: cols run across the '
                         'approach, so 0 suits a rover digging along +x and '
                         '-1.5708 one digging along -y. The pad turns about the '
                         'pile centre too; give --pad as if yaw were 0.')
    ap.add_argument('--base-z', type=float, default=GRADE,
                    help='height the bottom layer rests on (test drops)')
    ap.add_argument('--prefix', default='cube_',
                    help='model name prefix; give a second heap its own (cube_b_, ...) or its cubes '
                         'collide with the first heap\'s names. Keep it starting with cube_: the '
                         'missions and scorers find cubes by that')
    ap.add_argument('--remove', action='store_true')
    args = ap.parse_args()

    if args.remove:
        names = sorted(n for n in present_names(args.world)
                       if n.startswith('cube_') or n == 'sand_pad')
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda n: call(args.world, 'remove', 'gz.msgs.Entity',
                                       f'name: "{n}" type: MODEL'), names))
        print(f'removed {len(names)} cubes')
        return

    # BENCHES. One deep block cannot be dug a bucketful at a time: the 0.38 m
    # floor is longer than three 0.106 m rows, so its lip always ends UNDER the
    # fourth row, and lifting pries up the whole block behind it. Measured
    # 2026-10-16 on a 9-row block: the rover's rear came off the ground (pitch
    # +15 deg) as the arm lifted. Separate benches, each one bucket deep, put
    # the lip in a gap instead.
    depth = args.rows * (args.size + args.gap)
    span = args.benches * depth + (args.benches - 1) * args.bench_gap
    cubes = []
    for k in range(args.benches):
        cx = args.at[0] - span / 2 + depth / 2 + k * (depth + args.bench_gap)
        cubes += pile(cx, args.at[1], args.size, args.cols, args.rows,
                      args.layers, args.gap, args.base_z)
    cy_, sy_ = math.cos(args.yaw), math.sin(args.yaw)

    def turn(x, y):
        dx, dy = x - args.at[0], y - args.at[1]
        return args.at[0] + cy_ * dx - sy_ * dy, args.at[1] + sy_ * dx + cy_ * dy

    cubes = [turn(x, y) + (z,) for x, y, z in cubes]
    tmpdir = tempfile.mkdtemp(prefix='cac_cubes_')
    if args.pad[2] > 0:
        path = os.path.join(tmpdir, 'sand_pad.sdf')
        px, py = turn(args.pad[0], args.pad[1])
        with open(path, 'w') as f:
            f.write(PAD.format(x=px, y=py, z=GRADE - 0.05, yaw=args.yaw,
                               sx=args.pad[2], sy=args.pad[3]))
        call(args.world, 'create', 'gz.msgs.EntityFactory', f'sdf_filename: "{path}"')
    shade = [(0.80, 0.68, 0.45), (0.74, 0.62, 0.40), (0.86, 0.74, 0.52)]

    def spawn(n_xyz):
        n, (x, y, z) = n_xyz
        # One file per cube: the create service is handed a FILENAME and reads
        # it late, so a shared temp path races (spawn_sand.py, 2026-10-03).
        path = os.path.join(tmpdir, f'{args.prefix}{n}.sdf')
        r, g, b = shade[n % 3]
        with open(path, 'w') as f:
            f.write(CUBE.format(name=f'{args.prefix}{n}', x=x, y=y, z=z, yaw=args.yaw, s=args.size,
                                mass=args.mass, i=args.mass * args.size ** 2 / 6,
                                r=r, g=g, b=b))
        return 'true' in call(args.world, 'create', 'gz.msgs.EntityFactory',
                              f'sdf_filename: "{path}"')

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        ok = sum(ex.map(spawn, enumerate(cubes)))
    time.sleep(2.0)
    # The service answering true is not evidence the entity exists; read back.
    have = {n for n in present_names(args.world) if n.startswith(args.prefix)}
    print(f'spawned {ok}/{len(cubes)}, confirmed in world: {len(have)}')
    if len(have) != len(cubes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
