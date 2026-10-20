#!/usr/bin/env python3
"""
Park the rover so the sand bed lands in the middle of the arm's cut.

    python3 scripts/park_for_dig.py                 # show the move, do nothing
    python3 scripts/park_for_dig.py --apply
    python3 scripts/park_for_dig.py --apply --swing 1.047

SETUP, NOT AUTONOMY. This teleports the rover with the Gazebo pose service, so it
is a bench tool for getting a dig experiment lined up, in the same family as
pose_sample.py and map_snapshot.py. The mission has to drive itself into position
on its own; nothing here may ever end up in the control path.

WHY IT IS NEEDED. The bed and the arm start life aligned, because gen_sand.py
places the bed from the same rover pose the arm works from. They do not stay
aligned:

  * the grains settle and spread on the first few physics steps;
  * the rover WALKS. Measured over one dig, it moved 77 mm when the arm swung out
    to the side and leaned on the ground, and the swing axis goes with it.

Measured on one run, a bed authored at 0.42-0.66 m from the swing axis was at
0.32-0.55 m by the time the cut started, so most of the stroke swept clean ground
beside the pile. That looks exactly like a dig that cannot pick anything up,
which is a bad thing to be debugging when it is really a parking problem.

THE GEOMETRY. The cut runs the teeth from `teeth_from` inward to `teeth_to`, all
measured from the swing axis, at bearing yaw + swing. The bed wants to sit in the
middle of that, so:

    swing axis  = bed centroid - mid_cut * (cos(yaw + swing), sin(yaw + swing))
    base_footprint = swing axis - PIVOT_X * (cos yaw, sin yaw)

Yaw is left alone: turning the rover to suit would re-point the camera and the
whole marker route with it.
"""

import argparse
import math
import subprocess
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_kinematics as K            # noqa: E402
import sand_score                     # noqa: E402


def rover_yaw(quat):
    qx, qy, qz, qw = quat
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def plan(world, swing, teeth_from, teeth_to, half_angle=0.28):
    poses = sand_score.read_poses(world)
    rover = poses.get('cac_rover')
    if rover is None:
        return None, 'cac_rover is not in dynamic_pose/info: is the sim up?'
    (rx, ry, rz), quat = rover
    yaw = rover_yaw(quat)
    axis = (rx + K.PIVOT_X * math.cos(yaw), ry + K.PIVOT_X * math.sin(yaw))
    bearing = yaw + swing

    grains = []
    for name, pose in poses.items():
        if not name.startswith('sand_') or name == 'sand_pile':
            continue
        gx, gy, _ = pose[0]
        grains.append((gx, gy))
    if len(grains) < 3:
        return None, f'only {len(grains)} grains found; relaunch with sand:=true'

    cx = sum(g[0] for g in grains) / len(grains)
    cy = sum(g[1] for g in grains) / len(grains)
    mid = (teeth_from + teeth_to) / 2

    want_axis = (cx - mid * math.cos(bearing), cy - mid * math.sin(bearing))
    want_base = (want_axis[0] - K.PIVOT_X * math.cos(yaw),
                 want_axis[1] - K.PIVOT_X * math.sin(yaw))

    before = sorted(math.hypot(gx - axis[0], gy - axis[1]) for gx, gy in grains)
    after = sorted(math.hypot(gx - want_axis[0], gy - want_axis[1]) for gx, gy in grains)
    return {
        'yaw': yaw, 'rz': rz, 'from': (rx, ry), 'to': want_base,
        'move': math.hypot(want_base[0] - rx, want_base[1] - ry),
        'centroid': (cx, cy), 'grains': len(grains),
        'before': (before[0], before[-1]), 'after': (after[0], after[-1]),
    }, None


def apply(world, to, yaw, z):
    req = (f'name: "cac_rover", position: {{x: {to[0]:.4f}, y: {to[1]:.4f}, z: {z:.4f}}}, '
           f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}')
    out = subprocess.run(
        ['gz', 'service', '-s', f'/world/{world}/set_pose',
         '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
         '--timeout', '4000', '--req', req],
        capture_output=True, text=True)
    return out.stdout.strip() or out.stderr.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    ap.add_argument('--swing', type=float, default=-1.047)
    ap.add_argument('--teeth-from', type=float, default=0.65)
    ap.add_argument('--teeth-to', type=float, default=0.40)
    ap.add_argument('--apply', action='store_true')
    args = ap.parse_args()

    p, err = plan(args.world, args.swing, args.teeth_from, args.teeth_to)
    if err:
        print(err, file=sys.stderr)
        raise SystemExit(1)

    print(f'{p["grains"]} grains, centroid ({p["centroid"][0]:+.3f}, {p["centroid"][1]:+.3f})')
    print(f'cut runs the teeth {args.teeth_from:.2f} -> {args.teeth_to:.2f} m '
          f'from the swing axis, at slew {args.swing:+.3f}')
    print(f'  grains are now at r {p["before"][0]:.2f}..{p["before"][1]:.2f}')
    print(f'  after the move they would be at r {p["after"][0]:.2f}..{p["after"][1]:.2f}')
    print(f'rover ({p["from"][0]:+.3f}, {p["from"][1]:+.3f}) -> '
          f'({p["to"][0]:+.3f}, {p["to"][1]:+.3f}), a move of {p["move"] * 1000:.0f} mm')

    if not args.apply:
        print('\nnothing changed; pass --apply to move it')
        return
    # Teleporting does NOT zero velocity, so a model that was moving keeps moving
    # and every later reading is garbage. The rover is parked between phases, so
    # this is safe here, but it is the reason this is a between-runs tool.
    print(apply(args.world, p['to'], p['yaw'], p['rz']) or 'moved')


if __name__ == '__main__':
    main()
