#!/usr/bin/env python3
"""
Count how much sand is in the bucket, and where the rest of it is.

    python3 scripts/sand_score.py                       # one reading
    python3 scripts/sand_score.py --watch 60            # a line a second
    python3 scripts/sand_score.py --dump-at 1.97 3.32   # also score a dump

Reads Gazebo's dynamic_pose/info directly rather than any ROS topic, because
the sand chunks are plain links with no publisher of their own.

THE TRAP THIS SCRIPT EXISTS TO AVOID
====================================
`dynamic_pose/info` reports MODEL poses in the world frame but LINK poses
relative to their own model frame. `bucket_link` is a link of `cac_rover` and
each chunk is a link of `sand_pile`, so comparing the two numbers as published
compares a rover-relative pose against a world pose. On 2026-09-20 that read
back as "the bucket rose to z 1.11 while every chunk stayed at ground", which
is also exactly what a genuinely empty bucket looks like -- an uncomposed
comparison cannot tell a failed scoop from a successful one. Both transforms
have to be composed with their model pose first, which is what world_pose()
below does.

Capture is then a geometric test in the BUCKET's own frame, not a height
comparison: a chunk counts as captured when it sits inside the tray volume,
which is the only definition that survives the tray being tilted back.
"""

import argparse
import math
import subprocess
import sys
import time

# Scoop interior in the bucket frame, mirroring urdf/rover.urdf.xacro.
#
# THESE ARE THE BACKHOE'S NUMBERS. They used to be the front-loader tray's
# (BKT_L 0.24 hung BKT_HANG 0.12 below the pivot, walls 0.12 high), and after the
# arm was rebuilt those described a volume that no longer exists. The effect is
# quiet and bad: the scorer reported 5 grains in the bucket while the gripper held
# 24 and the picture showed a full scoop. A scorer measuring the wrong box does
# not look broken, it looks like a poor dig.
BKT_REACH, BKT_DEPTH, BKT_W = 0.26, 0.16, 0.30
CHUNK_R = 0.0125


def quat_rotate(q, v):
    x, y, z, w = q
    # v + 2w(q x v) + 2(q x (q x v))
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx))


def quat_inverse_rotate(q, v):
    return quat_rotate((-q[0], -q[1], -q[2], q[3]), v)


def compose(parent, child):
    """parent o child, each (position, quaternion) -> world pose of the child."""
    (px, py, pz), pq = parent
    (cx, cy, cz), cq = child
    rx, ry, rz = quat_rotate(pq, (cx, cy, cz))
    x, y, z, w = pq
    a, b, c, d = cq
    return ((px + rx, py + ry, pz + rz),
            (w * a + x * d + y * c - z * b,
             w * b - x * c + y * d + z * a,
             w * c + x * b - y * a + z * d,
             w * d - x * a - y * b - z * c))


def read_poses(world, timeout=6.0):
    """{name: (position, quaternion)} straight from dynamic_pose/info.

    Asked for as JSON (`gz topic --json-output`) rather than parsed out of the
    default text dump, which nests position and orientation under identical
    x/y/z keys and is easy to read back subtly wrong.

    Note what is NOT piped here: a gz or ROS CLI call whose pipe closes while it
    is still printing takes SIGPIPE, and Apport files a crash report that looks
    exactly like the sim falling over (seen 2026-08-30). This captures
    the whole output and parses it afterwards.
    """
    import json
    out = subprocess.run(
        ['gz', 'topic', '-e', '-t', f'/world/{world}/dynamic_pose/info', '-n', '1',
         '--json-output'],
        capture_output=True, text=True, timeout=timeout).stdout
    poses = {}
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        for entry in msg.get('pose', []):
            p = entry.get('position', {})
            q = entry.get('orientation', {})
            poses[entry.get('name', '')] = (
                (p.get('x', 0.0), p.get('y', 0.0), p.get('z', 0.0)),
                (q.get('x', 0.0), q.get('y', 0.0), q.get('z', 0.0), q.get('w', 1.0)))
    return poses


def world_pose(poses, model, link):
    """Compose a link's model-relative pose with its model's world pose.

    A static model never appears in dynamic_pose/info, and a model spawned at
    the origin with no pose is absent too, so a missing model means identity,
    not an error.
    """
    child = poses.get(link)
    if child is None:
        return None
    parent = poses.get(model, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
    return compose(parent, child)


def in_tray(bucket_world, chunk_world):
    """Is this grain inside the tray volume? Tested in the bucket's own frame.

    A volume test and not a height comparison, because the tray spends most of a
    cycle tilted back and a grain held against the back wall is 0.1 m lower than
    the lip beside it.
    """
    (bx, by, bz), bq = bucket_world
    cx, cy, cz = chunk_world[0]
    local = quat_inverse_rotate(bq, (cx - bx, cy - by, cz - bz))
    lx, ly, lz = local
    # Open at +x (the teeth) and +z (the top); floor BKT_DEPTH below the pivot.
    return (-CHUNK_R <= lx <= BKT_REACH + CHUNK_R
            and abs(ly) <= BKT_W / 2
            and -BKT_DEPTH - CHUNK_R <= lz <= CHUNK_R)


def score(world, dump_at=None, dump_radius=0.35):
    poses = read_poses(world)
    if not poses:
        return None, 'no poses on dynamic_pose/info: is the server up, and is GZ_PARTITION set?'

    bucket = world_pose(poses, 'cac_rover', 'bucket_link')
    if bucket is None:
        return None, ('bucket_link is not in dynamic_pose/info. This topic comes from the '
                      'scene broadcaster, not from the rover PosePublisher, so it should '
                      'be there whenever the link has moved; names seen were: '
                      + ', '.join(sorted(poses)[:12]))

    # 'sand_pile' is the MODEL entry, not a chunk; counting it inflates the total.
    chunks = sorted(n for n in poses if n.startswith('sand_') and n != 'sand_pile')
    if not chunks:
        return None, 'no sand chunks: relaunch with sand:=true'

    held, ground, dumped = [], [], []
    for name in chunks:
        chunk = world_pose(poses, 'sand_pile', name)
        x, y, z = chunk[0]
        if in_tray(bucket, chunk):
            held.append((name, x, y, z))
        else:
            ground.append((name, x, y, z))
            if dump_at is not None and math.hypot(x - dump_at[0], y - dump_at[1]) <= dump_radius:
                dumped.append(name)
    return {'bucket': bucket, 'held': held, 'ground': ground,
            'dumped': dumped, 'total': len(chunks)}, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    ap.add_argument('--watch', type=float, default=0.0, help='seconds to keep sampling')
    ap.add_argument('--interval', type=float, default=1.0)
    ap.add_argument('--dump-at', nargs=2, type=float, default=None, metavar=('X', 'Y'))
    ap.add_argument('--dump-radius', type=float, default=0.35)
    ap.add_argument('--verbose', action='store_true', help='list every chunk')
    args = ap.parse_args()

    deadline = time.time() + args.watch
    first = True
    while first or time.time() < deadline:
        first = False
        result, error = score(args.world, args.dump_at, args.dump_radius)
        if error:
            print(error, file=sys.stderr)
            raise SystemExit(1)
        (bx, by, bz), _ = result['bucket']
        line = (f'bucket world ({bx:.3f}, {by:.3f}, {bz:.3f})  '
                f'IN BUCKET {len(result["held"])}/{result["total"]}')
        if args.dump_at is not None:
            line += (f'  at dump point {len(result["dumped"])}/{result["total"]} '
                     f'(within {args.dump_radius:.2f} m)')
        print(line, flush=True)
        if args.verbose:
            for name, x, y, z in result['held']:
                print(f'    held   {name:9s} ({x:.3f}, {y:.3f}, {z:.3f})')
            for name, x, y, z in result['ground']:
                print(f'    loose  {name:9s} ({x:.3f}, {y:.3f}, {z:.3f})')
        if args.watch <= 0:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
