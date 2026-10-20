#!/usr/bin/env python3
"""
Spawn each sand grain as its own Gazebo MODEL, not as a link of one model.

    python3 scripts/spawn_sand.py                 # after sim.launch.py is up
    python3 scripts/spawn_sand.py --world cac_arena --remove

WHY THIS EXISTS. gen_sand.py writes models/sand_pile/model.sdf as a single model
containing one LINK per grain, which is fine for physics and wrong for everything
else:

  * `/world/<w>/set_pose` CANNOT MOVE A LINK. It accepts the request and returns
    `data: true`, then does nothing at all -- verified: a grain asked to go to
    z 0.8 stayed at 0.371. Scripted capture (sand_gripper.py) has to reposition
    grains, so they have to be models.
  * the parent model's own pose is meaningless. With 27 free links and no joints
    Gazebo still reports a `sand_pile` model pose, and it is garbage: measured at
    (3.569, -0.215, -1.158) while every grain sat correctly around (2.0, 1.7).
    Anything that composes link poses with it gets nonsense, which is a trap
    sand_score.py has to document and work around.

Spawning them separately removes both problems: each grain has a world pose that
is its own, settable and readable without composing anything.
"""

import argparse
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SDF = os.path.join(os.path.dirname(HERE), 'models', 'sand_pile', 'model.sdf')

GRAIN = """<?xml version="1.0" ?>
<sdf version="1.9">
  <model name="{name}">
    <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>
    <link name="link">
      <inertial>
        <mass>{mass:.5f}</mass>
        <inertia>
          <ixx>{inertia:.8f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{inertia:.8f}</iyy><iyz>0</iyz>
          <izz>{inertia:.8f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{s:.4f} {s:.4f} {s:.4f}</size></box></geometry>
        <surface>
          <friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction>
          <bounce><restitution_coefficient>0</restitution_coefficient></bounce>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><box><size>{s:.4f} {s:.4f} {s:.4f}</size></box></geometry>
        <material>
          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>
          <diffuse>{r2:.3f} {g2:.3f} {b2:.3f} 1</diffuse>
        </material>
      </visual>
    </link>
  </model>
</sdf>
"""

SAND_DENSITY = 1600.0


def grains_from_sdf(path):
    """(name, x, y, z, yaw, size, rgb) for every grain in the generated model."""
    text = open(path).read()
    out = []
    for block in re.findall(r'<link name="(sand_\d+)">(.*?)</link>', text, re.S):
        name, body = block
        pose = re.search(r'<pose>([^<]+)</pose>', body)
        size = re.search(r'<box><size>([\d.]+)', body)
        amb = re.search(r'<ambient>([^<]+)</ambient>', body)
        if not (pose and size):
            continue
        v = [float(t) for t in pose.group().strip('<pose>/').split()] \
            if False else [float(t) for t in pose.group(1).split()]
        rgb = [float(t) for t in amb.group(1).split()[:3]] if amb else [0.76, 0.66, 0.47]
        out.append((name, v[0], v[1], v[2], v[5] if len(v) > 5 else 0.0,
                    float(size.group(1)), rgb))
    return out


def call(world, service, reqtype, req, timeout=4000):
    return subprocess.run(
        ['gz', 'service', '-s', f'/world/{world}/{service}',
         '--reqtype', reqtype, '--reptype', 'gz.msgs.Boolean',
         '--timeout', str(timeout), '--req', req],
        capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    ap.add_argument('--sdf', default=SDF)
    ap.add_argument('--remove', action='store_true',
                    help='delete the grain models instead of spawning them')
    args = ap.parse_args()

    grains = grains_from_sdf(args.sdf)
    if not grains:
        print(f'no grains found in {args.sdf}; run gen_sand.py first', file=sys.stderr)
        raise SystemExit(1)

    if args.remove:
        for name, *_ in grains:
            call(args.world, 'remove', 'gz.msgs.Entity',
                 f'name: "{name}" type: MODEL')
        print(f'removed {len(grains)} grain models')
        return

    # A UNIQUE FILE PER GRAIN. Reusing one temp path races the create service:
    # it is handed a filename, not the bytes, and reads it when it gets round to
    # it, by which point the next grain has overwritten it. The duplicate name is
    # then rejected while the call still answers `true`, so the script reported
    # 27 spawned and the world contained 25, missing sand_0 and sand_15.
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix='cac_grains_')
    ok = 0
    for name, x, y, z, yaw, s, rgb in grains:
        mass = s ** 3 * SAND_DENSITY
        tmp = os.path.join(tmpdir, f'{name}.sdf')
        with open(tmp, 'w') as f:
            f.write(GRAIN.format(name=name, x=x, y=y, z=z, yaw=yaw, s=s, mass=mass,
                                 inertia=mass * (s * s + s * s) / 12,
                                 r=rgb[0], g=rgb[1], b=rgb[2],
                                 r2=rgb[0] + 0.06, g2=rgb[1] + 0.06, b2=rgb[2] + 0.05))
        if 'true' in call(args.world, 'create', 'gz.msgs.EntityFactory',
                          f'sdf_filename: "{tmp}"'):
            ok += 1
    # Read back, because the create service answering `true` is not evidence the
    # entity exists.
    import time
    time.sleep(2.0)
    out = subprocess.run(['gz', 'topic', '-e', '-t', f'/world/{args.world}/pose/info',
                          '-n', '3', '--json-output'],
                         capture_output=True, text=True, timeout=15).stdout
    import json as _json
    present = set()
    for line in out.splitlines():
        if not line.strip().startswith('{'):
            continue
        for e in _json.loads(line).get('pose', []):
            present.add(e.get('name', ''))
    wanted = {g[0] for g in grains}
    missing = sorted(wanted - present, key=lambda n: int(n.split('_')[1]))
    print(f'spawned {ok} of {len(grains)}; {len(wanted & present)} confirmed in the world')
    if missing:
        print(f'  MISSING: {missing}')
        raise SystemExit(1)
    print('each grain now has its own world pose: readable without composing, '
          'and settable, which a link pose is not')


if __name__ == '__main__':
    main()
