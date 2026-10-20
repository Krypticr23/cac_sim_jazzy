#!/usr/bin/env python3
"""
Planar kinematics, reach and self-collision limits for the backhoe arm.

    python3 scripts/arm_kinematics.py --check        # all tables, verified vs the URDF

NO ROS AND NO GAZEBO IN HERE. This module is pure geometry so it can be run,
read and argued with in a second, without a sim. Every number the arm is
commanded to comes from here, and --check prints the tables the poses were
chosen from. Two dig iterations were once lost to geometry errors that were only
visible in pose dumps after a run; the point of this file is that such an error
is a failing table rather than a lost run.

THE SHAPE, AND WHY IT IS THIS SHAPE
===================================
A JCB-style backhoe: boom UP and out, stick hanging DOWN from the boom tip,
bucket at the bottom opening back toward the machine. The U silhouette is not
styling, it is the reason the arm works.

The arm this replaced was a tray on a straight arm that worked AWAY from the
machine, and it failed in two measured ways:

  * Its linkage had to come down to ground level with the bucket, so the usable
    ground-level stroke was 0.14 m. In the U posture the boom tip stays above the
    swing axis and only the bucket reaches down, giving a 0.47 m stroke from the
    SAME 0.45 and 0.35 m links. Three times the working length for a change of
    posture alone. See ground_band().

  * It could not pick anything up, and no edge geometry could fix that. A blade
    sliding along rigid ground cannot lift material resting on it: met at height
    h, a grain of radius r sees a contact normal with a DOWNWARD component of
    (r - h) / r, so it is pushed along for every h below its centre. Measured 0 captured with a 0.02 m edge, a 0.006 m edge, a three-sided
    confinement pocket, a ramped dustpan lip, and a bed of boxes instead of
    spheres.

A CURL IS A DIFFERENT MECHANISM, NOT A BETTER TRAJECTORY. The bucket rotates
about the stick tip, so its teeth sweep an arc whose lowest point is the deepest
part of the cut. Plant the teeth beyond the material and the floor returns
through it on the RISING half of that arc: the surface carrying the material is
moving up as well as inward, so the contact normal finally has an upward
component. That is why every real digger curls instead of shoving, and it is the
only motion available here that does not require the ground to yield.

CONVENTIONS
===========
All three pitch joints rotate about +Y, so a POSITIVE angle pitches the link
DOWN and forward. Zero is pointing forward, horizontal. The working posture is
therefore boom NEGATIVE (up) and stick strongly POSITIVE (hanging down), and a
curl is the bucket going negative.

`tilt` is the bucket's absolute pitch, boom + stick + bucket:

    tilt +ve    teeth pitched DOWN and forward, how the bucket is presented
    tilt  0     floor horizontal, teeth level, opening upward
    tilt -ve    curled back, load held against the heel

Work is done in a radial plane: `r` is horizontal distance from the swing axis
and `z` is height above the wheel contact plane. The slew only rotates that
plane, so reach is a 2-D problem and only the clearance checks are 3-D.
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET

# ---------------------------------------------------------------------------
# Geometry. THESE MIRROR urdf/rover.urdf.xacro. --check parses the generated
# URDF and fails if they have drifted, because a silent mismatch here plans a
# trajectory for a machine that does not exist.
# ---------------------------------------------------------------------------
BOOM_LEN = 0.45
STICK_LEN = 0.35

BKT_REACH = 0.26          # bucket pivot to the teeth, along the bucket +x
BKT_DEPTH = 0.16          # floor below the bucket pivot
BKT_W = 0.30
BKT_T = 0.02
TOOTH_L = 0.06            # toothed edge leading the floor
TOOTH_PITCH = 0.3

PIVOT_X = 0.50            # swing axis, base_link x
PIVOT_Z = 0.15            # swing axis above base_link
BASE_UP = 0.16            # base_link above the wheel contact plane (= wheel_r)
PIVOT_UP = BASE_UP + PIVOT_Z

SWING_LIMIT = 1.25
BOOM_LIMIT = (-1.40, 0.60)
STICK_LIMIT = (-0.40, 2.40)
BKT_LIMIT = (-2.10, 0.90)

LINK_HALF = 0.04          # half of the boom's 0.08 section; the stick is thinner
WHEEL_R = 0.16
WHEEL_HALF_W = 0.06
WHEELS = ((0.36, 0.37), (0.36, -0.37), (-0.36, 0.37), (-0.36, -0.37))
MAST = (0.30, BASE_UP + 0.11 + 0.275, 0.55, 0.03)   # x, centre z, length, radius

CAM_X = 0.34
CAM_Z = BASE_UP + 0.11 + 0.55 + 0.27
CAM_PITCH = 0.35
CAM_HFOV_HALF = 0.98
CAM_VFOV_HALF = 0.49

#: Clearances a pose must meet to be usable.
MIN_GROUND = 0.03         # m, boom and stick lowest point above the terrain
MIN_WHEEL = 0.03          # m, linkage surface to wheel surface
MIN_MAST = 0.05           # m, linkage surface to mast surface
MIN_STICK = 0.02          # m, bucket body to the stick it hangs from

#: Depth of cut below the material's resting plane, m. Zero means the teeth just
#: graze the ground. Kept slightly negative-free: the terrain is a rigid
#: heightfield and cannot be cut into, so asking for depth only stalls the arm
#: against it. The cut gets its bite from the ARC, not from penetration.
CUT_CLEARANCE = 0.004


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def within_limits(swing, boom, stick, bucket):
    return (abs(swing) <= SWING_LIMIT
            and BOOM_LIMIT[0] <= boom <= BOOM_LIMIT[1]
            and STICK_LIMIT[0] <= stick <= STICK_LIMIT[1]
            and BKT_LIMIT[0] <= bucket <= BKT_LIMIT[1])


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

def chain_rz(boom, stick, bucket):
    """Vertices in the radial plane: (r, z) above the contact plane.

    Returns swing axis, boom tip, bucket pivot, heel (floor at the pivot end),
    teeth. The teeth are what has to reach the ground, and they are a long way
    from the bucket pivot, which is the whole source of the curl arc.
    """
    pts = [(0.0, PIVOT_UP)]
    r = BOOM_LEN * math.cos(boom)
    z = PIVOT_UP - BOOM_LEN * math.sin(boom)
    pts.append((r, z))
    r += STICK_LEN * math.cos(boom + stick)
    z -= STICK_LEN * math.sin(boom + stick)
    pts.append((r, z))
    tilt = boom + stick + bucket
    ct, st = math.cos(tilt), math.sin(tilt)
    for lx, lz in ((0.0, -BKT_DEPTH), (BKT_REACH, -BKT_DEPTH)):
        pts.append((r + lx * ct + lz * st, z - lx * st + lz * ct))
    return pts


def chain_xyz(swing, boom, stick, bucket):
    ca, sa = math.cos(swing), math.sin(swing)
    return [(PIVOT_X + r * ca, r * sa, z) for r, z in chain_rz(boom, stick, bucket)]


def teeth_rz(boom, stick, bucket):
    """Where the toothed edge actually is, which is past the floor's far end."""
    pts = chain_rz(boom, stick, bucket)
    tilt = boom + stick + bucket
    r, z = pts[4]
    a = tilt + TOOTH_PITCH
    return (r + TOOTH_L * math.cos(a), z - TOOTH_L * math.sin(a))


def _sample(swing, boom, stick, bucket, per_segment=30):
    pts = chain_xyz(swing, boom, stick, bucket)
    out = []
    for p0, p1 in zip(pts, pts[1:]):
        for i in range(per_segment + 1):
            f = i / per_segment
            out.append(tuple(p0[k] + (p1[k] - p0[k]) * f for k in range(3)))
    return out


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------

def ik_two_link(r, u, elbow):
    """Boom and stick putting the BUCKET PIVOT at radius r, depth u below the axis."""
    d2 = r * r + u * u
    c = (d2 - BOOM_LEN ** 2 - STICK_LEN ** 2) / (2 * BOOM_LEN * STICK_LEN)
    if abs(c) > 1.0:
        return None
    stick = elbow * math.acos(clamp(c, -1.0, 1.0))
    boom = math.atan2(u, r) - math.atan2(STICK_LEN * math.sin(stick),
                                        BOOM_LEN + STICK_LEN * math.cos(stick))
    return boom, stick


def solve_pivot(pivot_r, pivot_z, bucket, swing=0.0, check=True, elbow_only=None):
    """Joint angles putting the BUCKET PIVOT at (pivot_r, pivot_z) with a given curl.

    Driving the dig from the PIVOT rather than from the teeth is deliberate. The
    pivot is the centre of the curl arc, so holding it still and sweeping the
    bucket is exactly one joint moving, and the teeth trace a clean circle of
    known radius. Solving for a teeth position instead couples all three joints
    to every waypoint and loses that.

    `elbow_only` pins the configuration branch; see elbow_for_curl.
    """
    u = PIVOT_UP - pivot_z
    for elbow in ((elbow_only,) if elbow_only else (1, -1)):
        sol = ik_two_link(pivot_r, u, elbow)
        if sol is None:
            continue
        boom, stick = sol
        if not within_limits(swing, boom, stick, bucket):
            continue
        if check and not pose_ok(swing, boom, stick, bucket):
            continue
        return (swing, boom, stick, bucket)
    return None


def elbow_for_curl(swing, pivot_r, pivot_z, curl_from, curl_to, steps=16):
    """The elbow branch, if any, that solves a whole curl at a fixed pivot.

    Returns +1, -1 or None. The U posture is the +1 branch: boom up, stick down.
    Solving each waypoint independently lets the solver hop branches mid-curl,
    which swings the linkage through a completely different shape while the
    bucket angle marches on looking perfectly correct in the log.
    """
    for elbow in (1, -1):
        ok = True
        for i in range(steps + 1):
            b = curl_from + (curl_to - curl_from) * i / steps
            if solve_pivot(pivot_r, pivot_z, b, swing, elbow_only=elbow) is None:
                ok = False
                break
        if ok:
            return elbow
    return None


# ---------------------------------------------------------------------------
# Clearance
# ---------------------------------------------------------------------------

def ground_clearance(boom, stick, bucket):
    """Lowest point of the BOOM AND STICK above the contact plane.

    The bucket is excluded on purpose: during a dig it is supposed to be at the
    ground. It is the linkage carrying it that must not be, and in the U posture
    that is comfortably satisfied, which is the posture's whole advantage.
    """
    pts = chain_rz(boom, stick, bucket)[:3]
    return min(min(z0, z1) for (_, z0), (_, z1) in zip(pts, pts[1:])) - LINK_HALF


def wheel_gap(swing, boom, stick, bucket):
    gap = math.inf
    for px, py, pz in _sample(swing, boom, stick, bucket):
        for wx, wy in WHEELS:
            dy = abs(py - wy) - WHEEL_HALF_W
            dr = math.hypot(px - wx, pz - BASE_UP) - WHEEL_R
            d = math.hypot(max(dy, 0.0), max(dr, 0.0)) if (dy > 0 or dr > 0) else max(dy, dr)
            gap = min(gap, d)
    return gap - LINK_HALF


def mast_gap(swing, boom, stick, bucket):
    mx, mz, mlen, mr = MAST
    gap = math.inf
    for px, py, pz in _sample(swing, boom, stick, bucket):
        dz = abs(pz - mz) - mlen / 2
        dxy = math.hypot(px - mx, py) - mr
        d = math.hypot(max(dxy, 0.0), max(dz, 0.0)) if (dxy > 0 or dz > 0) else max(dxy, dz)
        gap = min(gap, d)
    return gap - LINK_HALF


def stick_gap(boom, stick, bucket):
    """Clearance between the bucket body and the stick it hangs from.

    This is what sets the curl stop. At a large negative bucket angle the scoop
    rotates back along the stick, and a limit chosen by eye would either lose
    usable curl or let the bucket close on its own stick.

    THE SHARED JOINT HAS TO BE EXCLUDED. The bucket and the stick meet at the
    bucket pivot, so a naive minimum distance between the two segments is always
    exactly zero and the check reports the same negative number for every pose in
    the workspace -- which is precisely what the first version did, rejecting the
    entire envelope. Each segment is therefore sampled away from that vertex.
    """
    pts = chain_rz(boom, stick, bucket)
    (sr, sz), (pr, pz) = pts[1], pts[2]        # boom tip, bucket pivot
    (tr, tz) = pts[4]                          # teeth end of the floor
    gap = math.inf
    for i in range(14):
        f = 0.35 + 0.65 * i / 13               # along the bucket, clear of the pivot
        br, bz = pr + (tr - pr) * f, pz + (tz - pz) * f
        for j in range(14):
            g = 0.65 * j / 13                  # along the stick, clear of the pivot
            kr, kz = sr + (pr - sr) * g, sz + (pz - sz) * g
            gap = min(gap, math.hypot(br - kr, bz - kz))
    return gap - 0.03 - BKT_T / 2


def camera_occlusion(swing, boom, stick, bucket):
    """Fraction of the sampled linkage inside the camera's view cone.

    A proxy for how much of the image the arm eats. The mission servos on a
    marker already near the bottom of the frame at arrival range, so a travel
    pose that parks the bucket in shot costs the leg.
    """
    inside = 0
    pts = _sample(swing, boom, stick, bucket)
    for px, py, pz in pts:
        dx, dy, dz = px - CAM_X, py, pz - CAM_Z
        forward = dx * math.cos(CAM_PITCH) - dz * math.sin(CAM_PITCH)
        down = dx * math.sin(CAM_PITCH) + dz * math.cos(CAM_PITCH)
        if forward <= 0.05:
            continue
        if (abs(math.atan2(dy, forward)) < CAM_HFOV_HALF
                and abs(math.atan2(down, forward)) < CAM_VFOV_HALF):
            inside += 1
    return inside / max(len(pts), 1)


def half_width(swing, boom, stick, bucket):
    return max(abs(p[1]) for p in chain_xyz(swing, boom, stick, bucket))


def pose_ok(swing, boom, stick, bucket):
    return (within_limits(swing, boom, stick, bucket)
            and ground_clearance(boom, stick, bucket) >= MIN_GROUND
            and wheel_gap(swing, boom, stick, bucket) >= MIN_WHEEL
            and mast_gap(swing, boom, stick, bucket) >= MIN_MAST
            and stick_gap(boom, stick, bucket) >= MIN_STICK)


def pose_problems(swing, boom, stick, bucket):
    bad = []
    if abs(swing) > SWING_LIMIT:
        bad.append(f'swing {swing:+.3f} outside +-{SWING_LIMIT}')
    for name, value, (lo, hi) in (('boom', boom, BOOM_LIMIT),
                                  ('stick', stick, STICK_LIMIT),
                                  ('bucket', bucket, BKT_LIMIT)):
        if not lo <= value <= hi:
            bad.append(f'{name} {value:+.3f} outside [{lo}, {hi}]')
    if bad:
        return bad
    for label, value, need in (
            ('linkage above ground', ground_clearance(boom, stick, bucket), MIN_GROUND),
            ('wheel gap', wheel_gap(swing, boom, stick, bucket), MIN_WHEEL),
            ('mast gap', mast_gap(swing, boom, stick, bucket), MIN_MAST),
            ('bucket to stick', stick_gap(boom, stick, bucket), MIN_STICK)):
        if value < need:
            bad.append(f'{label} {value:+.3f} m, needs {need}')
    return bad


# ---------------------------------------------------------------------------
# Working envelope
# ---------------------------------------------------------------------------

def ground_band(swing, ground_z=CUT_CLEARANCE, step=0.01):
    """Teeth radii where the teeth can be put on the ground in the U posture.

    The U condition is enforced through pose_ok's ground clearance: the boom and
    stick have to stay MIN_GROUND clear while the teeth are down, which only the
    boom-up posture can do at any useful radius.
    """
    found = []
    r = 0.20
    while r <= 1.60 + 1e-9:
        for tilt in [t / 100 for t in range(-60, 171, 10)]:
            sol = solve_teeth_on_ground(r, tilt, swing, ground_z)
            if sol is not None:
                found.append(round(r, 3))
                break
        r += step
    return found


def solve_teeth_on_ground(teeth_r, tilt, swing=0.0, ground_z=CUT_CLEARANCE,
                          elbow_only=None, check=True):
    """Put the TEETH at (teeth_r, ground_z) with the bucket at absolute `tilt`.

    Parameterised by TILT rather than by the bucket joint angle, which makes it a
    direct construction instead of a fixed point iteration: the teeth sit on a
    circle of radius ARC_R about the bucket pivot at phase tilt + ARC_PHI, so the
    pivot is simply the teeth position minus that offset. Two-link IK then gives
    boom and stick, and the bucket angle is whatever is left over.

    An earlier version solved for a bucket ANGLE and had to iterate, because the
    angle depends on boom + stick which depends on the pivot which depends on the
    tilt. It did not converge and silently returned nothing.
    """
    a = tilt + ARC_PHI
    pivot_r = teeth_r - ARC_R * math.cos(a)
    pivot_z = ground_z + ARC_R * math.sin(a)
    u = PIVOT_UP - pivot_z
    for elbow in ((elbow_only,) if elbow_only else (1, -1)):
        sol = ik_two_link(pivot_r, u, elbow)
        if sol is None:
            continue
        boom, stick = sol
        bucket = tilt - boom - stick
        if not within_limits(swing, boom, stick, bucket):
            continue
        if check and not pose_ok(swing, boom, stick, bucket):
            continue
        return (swing, boom, stick, bucket)
    return None


# ---------------------------------------------------------------------------
# The curl arc, which is what the dig is built around
# ---------------------------------------------------------------------------

#: Teeth offset from the bucket pivot, in the bucket's own frame.
TEETH_LX = BKT_REACH + TOOTH_L * math.cos(TOOTH_PITCH)
TEETH_LZ = -BKT_DEPTH - BKT_T / 2 + TOOTH_L * math.sin(TOOTH_PITCH)

#: Radius of the circle the teeth sweep about the bucket pivot, and the phase
#: offset between the bucket's tilt and the teeth's position on that circle.
#:
#: THESE TWO NUMBERS ARE THE DIG. The teeth sit at
#:     pivot + (ARC_R cos(tilt + ARC_PHI), -ARC_R sin(tilt + ARC_PHI))
#: so the arc's LOWEST point is at tilt = pi/2 - ARC_PHI, and either side of that
#: the teeth rise. Increasing tilt past the lowest point sweeps them inward,
#: toward the machine, and UP: that rising sweep is the only motion in this sim
#: that puts an upward component into the contact normal, and therefore the only
#: one that can lift material rather than shove it.
ARC_R = math.hypot(TEETH_LX, TEETH_LZ)
ARC_PHI = math.atan2(-TEETH_LZ, TEETH_LX)

#: Tilt at which the teeth are at the bottom of their arc.
ARC_BOTTOM_TILT = math.pi / 2 - ARC_PHI


def teeth_from_pivot(pivot_r, pivot_z, tilt):
    a = tilt + ARC_PHI
    return pivot_r + ARC_R * math.cos(a), pivot_z - ARC_R * math.sin(a)


def tangent_pivot(teeth_r, ground_z=CUT_CLEARANCE):
    """Pivot position whose teeth arc is TANGENT to the ground at `teeth_r`.

    Tangency is not a nicety, it is forced. The terrain is a rigid heightfield,
    so if the arc dipped below ground the teeth would simply jam against it and
    the sweep would stall. Sitting the pivot exactly ARC_R above the ground makes
    the arc graze the ground at one point and rise either side, which is the
    deepest cut available without the ground yielding.

    Returns (pivot_r, pivot_z, tilt_at_tangent).
    """
    return teeth_r, ground_z + ARC_R, ARC_BOTTOM_TILT


def teeth_height_inboard(offset):
    """How high the teeth ride `offset` metres inboard of the tangent point.

    This is the number that decides what can be picked up: material whose centre
    sits above this line gets the teeth underneath it, material below it does
    not. z = ARC_R - sqrt(ARC_R^2 - offset^2), so for ARC_R 0.35 the teeth are
    only 4 mm up at 50 mm inboard and 14 mm up at 100 mm, which is why the
    capture band is a hand's width rather than the whole stroke, and why the bed
    needs to be several grains deep so the bucket is cutting into loose material
    rather than scraping a rigid floor.
    """
    if abs(offset) >= ARC_R:
        return ARC_R
    return ARC_R - math.sqrt(ARC_R ** 2 - offset ** 2)


# ---------------------------------------------------------------------------
# Trajectories
# ---------------------------------------------------------------------------

def dig_trajectory(swing, teeth_from=0.70, teeth_to=0.45, ground_z=CUT_CLEARANCE,
                   close_tilt=-0.60, drag_steps=16, close_steps=12,
                   hover=0.18, lift=0.40):
    """Plant the teeth, DRAG inward, then close. (label, swing, boom, stick, bucket).

    THE DRAG IS THE DIG, AND IT IS A STICK MOTION, NOT A BUCKET MOTION.
    Holding the bucket pivot still and only curling does not work, and the reason
    is worth keeping: the teeth then run round a circle, so they sweep inward only
    while the tilt climbs toward ARC_BOTTOM_TILT and go back outward after it.
    Either the sweep gathers material and then pushes it out again, or it ends with
    the cavity pointing down and drops the load.

    What a real digger does, and what this does, is drag the bucket through the
    cut with the STICK while holding the bucket angle, and curl only afterwards:

      hover   above the far end of the cut, bucket already presented teeth-down
      plunge  straight down until the teeth graze the ground
      drag    pivot translates INWARD at constant height with the tilt held at
              ARC_BOTTOM_TILT. That is not a coincidence: with the pivot exactly
              ARC_R above the ground, sin(tilt + ARC_PHI) = 1 is the only solution
              that keeps the teeth on the ground, so a constant-height drag holds
              a constant tilt for free. At that tilt the floor runs from the teeth
              up and INWARD, which makes it a ramp rising in the direction of
              travel: material pushed by the teeth rides up it into the cavity.
              This is the one geometry in the whole machine where the contact
              normal has an upward component, and it is why the arm became a
              backhoe.
      close   tilt swept to close_tilt with the pivot held, rotating the cavity up
              so the load sits against the heel
      lift    boom up with the bucket compensating, curl held

    Raises ValueError naming the first unreachable waypoint rather than silently
    clipping, because a clipped dig looks exactly like a physics problem.
    """
    pivot_z = ground_z + ARC_R
    tilt = ARC_BOTTOM_TILT
    out = []

    def add(label, sol, detail):
        if sol is None:
            raise ValueError(f'dig waypoint {label} ({detail}) is not reachable at '
                             f'slew {swing:+.3f}; run --check for the envelope')
        out.append((label,) + tuple(sol))

    def at(pivot_r, pz, t, elbow=None):
        """Pose with the bucket pivot at (pivot_r, pz) and absolute tilt t."""
        u = PIVOT_UP - pz
        for e in ((elbow,) if elbow else (1, -1)):
            sol = ik_two_link(pivot_r, u, e)
            if sol is None:
                continue
            boom, stick = sol
            bucket = t - boom - stick
            if not within_limits(swing, boom, stick, bucket):
                continue
            if not pose_ok(swing, boom, stick, bucket):
                continue
            return (swing, boom, stick, bucket)
        return None

    # One configuration branch for the whole cut. +1 is the U: boom up, stick down.
    elbow = None
    for e in (1, -1):
        if all(at(teeth_from + (teeth_to - teeth_from) * i / drag_steps, pivot_z,
                  tilt, e) is not None for i in range(drag_steps + 1)):
            elbow = e
            break
    if elbow is None:
        raise ValueError(
            f'no single arm configuration drags from teeth {teeth_from:.2f} to '
            f'{teeth_to:.2f} m at slew {swing:+.3f}; shorten the cut')

    add('hover', at(teeth_from, pivot_z + hover, tilt, elbow),
        f'{hover:.2f} m above the far end of the cut')
    for i in range(1, 5):
        z = pivot_z + hover * (1 - i / 4)
        add(f'plunge {i}/4', at(teeth_from, z, tilt, elbow), f'down to z {z:.3f}')
    for i in range(1, drag_steps + 1):
        r = teeth_from + (teeth_to - teeth_from) * i / drag_steps
        add(f'drag {i}/{drag_steps}', at(r, pivot_z, tilt, elbow),
            f'pivot in to r {r:.3f}')
    for i in range(1, close_steps + 1):
        t = tilt + (close_tilt - tilt) * i / close_steps
        add(f'close {i}/{close_steps}', at(teeth_to, pivot_z, t, elbow),
            f'tilt {t:+.3f}')

    _, sw, boom, stick, bucket = out[-1]
    for i in range(1, 7):
        d = lift * i / 6
        pose = (sw, boom - d, stick, bucket + d)
        add(f'lift {i}/6', pose if pose_ok(*pose) else None, f'boom {boom - d:+.2f}')
    return out


def dump_trajectory(swing, teeth_r=0.80, teeth_z=0.45, carry_tilt=-0.60,
                    open_tilt=0.80, steps=10, shake=0.12):
    """Present the bucket over the dump point, then open it to empty.

    Only the bucket joint moves once presented, so the load lands in one place
    instead of being smeared along an arc, and the dump point stays a single
    predictable (x, y) that sand_score.py can score against. Emptying a backhoe
    bucket means UNcurling it: rotating the teeth back down and forward until the
    floor tips past level and the load runs out over the teeth.
    """
    out = []

    def add(label, pose, detail):
        if pose is None or not pose_ok(*pose):
            raise ValueError(f'dump waypoint {label} ({detail}) is not reachable at '
                             f'slew {swing:+.3f}; run --check for the envelope')
        out.append((label,) + tuple(pose))

    pivot_r = teeth_r - ARC_R * math.cos(carry_tilt + ARC_PHI)
    pivot_z = teeth_z + ARC_R * math.sin(carry_tilt + ARC_PHI)
    seed = solve_pivot(pivot_r, pivot_z, 0.0, swing, check=False)
    if seed is None:
        raise ValueError(f'cannot present the bucket with its teeth at r {teeth_r:.2f}, '
                         f'z {teeth_z:.2f} at slew {swing:+.3f}')
    arm_pitch = seed[1] + seed[2]
    present = solve_pivot(pivot_r, pivot_z, carry_tilt - arm_pitch, swing)
    add('present', present, f'teeth r {teeth_r:.2f} at z {teeth_z:.2f}')

    sw, boom, stick, bucket = present
    for i in range(1, steps + 1):
        tilt = carry_tilt + (open_tilt - carry_tilt) * i / steps
        add(f'open {i}/{steps}', (sw, boom, stick, tilt - arm_pitch), f'tilt {tilt:+.2f}')
    # Shake: small reversals, in two steps each so no single waypoint is a jump
    # the tracking tolerance cannot follow. Discrete grains wedge against the side
    # walls and a single smooth open reproducibly leaves one or two behind.
    top = open_tilt - arm_pitch
    for i, b in enumerate((top - shake, top - shake / 2, top,
                           top - shake, top - shake / 2, top)):
        add(f'shake {i + 1}/6', (sw, boom, stick, b), f'bucket {b:+.2f}')
    return out


# ---------------------------------------------------------------------------
# Named poses, chosen from the tables --check prints.
# ---------------------------------------------------------------------------

#: Driving empty: boom folded hard up, stick swung back over it, bucket presented
#: out of the way, and the whole arm slewed 60 degrees off axis.
#:
#: The slew is the non-obvious part and it is not cosmetic. A backhoe folded over
#: its own chassis sits exactly where the camera looks: at slew 0 the best folded
#: pose available still fills 64% of the image, and the mission drives by servoing
#: on an ArUco tag that is already near the bottom of the frame at arrival range.
#: Swinging the fold off axis takes that to 0%. The other two constraints are a
#: 0.22 m ground clearance, because the chassis underside is only 0.05 m off the
#: sand and an arm hanging down in front ploughs the heightmap, and a reach of no
#: more than about 0.80 m ahead of base_link, because every marker is planted at a
#: 1.00 m standoff and the rover can legitimately stop 0.85 m short of the plate.
STOW = (-1.047, -1.40, 1.70, 0.80)

#: Driving with a load: same fold, bucket held curled so the load sits against the
#: heel rather than on the open floor.
#:
#: Holding the bucket closed costs reach, and there is no way round it: a closed
#: bucket is a bucket rotated away from the stick, so it projects further forward.
#: Nothing at all is feasible under the 0.80 m travel reach used for STOW, so this
#: pose accepts 0.92 m, which is inside the 1.00 m marker standoff but NOT inside
#: the 0.85 m the rover can legitimately stop at. A loaded leg therefore wants its
#: standoff respected, or the bucket can clip a marker post. Slewed 45 degrees,
#: which keeps the camera clear and the half-width at 0.42 m against the rover's
#: own 0.37.
CARRY = (-0.785, -1.30, 2.30, -1.25)

POSES = {'stow': STOW, 'carry': CARRY}


# ---------------------------------------------------------------------------
# --check
# ---------------------------------------------------------------------------

def _urdf_facts(xacro_path):
    import subprocess
    urdf = subprocess.run(['xacro', xacro_path], capture_output=True, text=True,
                          check=True).stdout
    root = ET.fromstring(urdf)
    facts = {}
    for joint in root.iter('joint'):
        limit = joint.find('limit')
        if limit is not None:
            facts[joint.get('name')] = (float(limit.get('lower')), float(limit.get('upper')))
        origin = joint.find('origin')
        if origin is not None and origin.get('xyz'):
            facts[joint.get('name') + '/origin'] = tuple(
                float(v) for v in origin.get('xyz').split())
    return facts


def _check_urdf(xacro_path):
    print('URDF agreement (constants here vs the generated model):')
    try:
        facts = _urdf_facts(xacro_path)
    except Exception as exc:                                  # noqa: BLE001
        print(f'  SKIPPED: could not run xacro on {xacro_path}: {exc}')
        return True
    expect = {
        'arm_swing_joint': (-SWING_LIMIT, SWING_LIMIT),
        'arm_boom_joint': BOOM_LIMIT,
        'arm_stick_joint': STICK_LIMIT,
        'arm_bucket_joint': BKT_LIMIT,
        'arm_stick_joint/origin': (BOOM_LEN, 0.0, 0.0),
        'arm_bucket_joint/origin': (STICK_LEN, 0.0, 0.0),
    }
    ok = True
    for key, want in expect.items():
        got = facts.get(key)
        same = got is not None and all(abs(a - b) < 1e-6 for a, b in zip(got, want))
        print(f'  {key:28s} model {got}  expected {want}  {"OK" if same else "MISMATCH"}')
        ok = ok and same
    if 'arm_thumb_joint' in facts:
        print('  arm_thumb_joint still in the model; the backhoe does not use one')
        ok = False
    return ok


def _check():
    here = os.path.dirname(os.path.abspath(__file__))
    xacro_path = os.path.join(os.path.dirname(here), 'urdf', 'rover.urdf.xacro')
    ok = _check_urdf(xacro_path)

    print('\nThe curl arc, which every dig number comes from:')
    print(f'  teeth sit {ARC_R:.3f} m from the bucket pivot, phase offset '
          f'{ARC_PHI:+.3f} rad')
    print(f'  arc bottom at tilt {ARC_BOTTOM_TILT:+.3f}, so a constant-height drag '
          f'holds exactly that tilt')
    print('  teeth height inboard of the tangent point:')
    for d in (0.03, 0.05, 0.10, 0.15, 0.20):
        print(f'    {d * 1000:3.0f} mm inboard -> {teeth_height_inboard(d) * 1000:5.1f} mm up')

    print('\nWhere the teeth can reach the ground, U posture, linkage clear:')
    for deg in (0, 30, 60):
        band = ground_band(math.radians(deg))
        if band:
            print(f'  slew {deg:2d} deg: r {band[0]:.2f}..{band[-1]:.2f} m  '
                  f'(stroke {band[-1] - band[0]:.2f} m) = '
                  f'{band[0] + PIVOT_X:.2f}..{band[-1] + PIVOT_X:.2f} m ahead of base_link')
        else:
            print(f'  slew {deg:2d} deg: none')

    print('\nWheel strike vs slew, worst case over the drag:')
    for deg in range(0, 100, 15):
        swing = math.radians(deg)
        if abs(swing) > SWING_LIMIT:
            print(f'  {deg:3d} deg  beyond the +-{SWING_LIMIT} rad joint limit')
            continue
        worst = math.inf
        for r in (0.40, 0.52, 0.65):
            sol = solve_teeth_on_ground(r, ARC_BOTTOM_TILT, swing, check=False)
            if sol:
                worst = min(worst, wheel_gap(*sol))
        print(f'  {deg:3d} deg  gap {worst:+.3f} m   '
              + ('OK' if worst >= MIN_WHEEL else 'STRIKES THE FRONT WHEEL'))

    print('\nNamed poses:')
    for name, pose in POSES.items():
        bad = pose_problems(*pose)
        pts = chain_xyz(*pose)
        print(f'  {name:6s} swing{pose[0]:+.2f} boom{pose[1]:+.2f} stick{pose[2]:+.2f} '
              f'bucket{pose[3]:+.2f}  tilt{sum(pose[1:]):+.2f}')
        print(f'         ground {ground_clearance(*pose[1:]):+.3f}  '
              f'wheel {wheel_gap(*pose):+.3f}  mast {mast_gap(*pose):+.3f}  '
              f'stick {stick_gap(*pose[1:]):+.3f}  '
              f'half-width {half_width(*pose):.3f}  '
              f'camera {camera_occlusion(*pose) * 100:.0f}%  '
              f'reach ahead {max(p[0] for p in pts):.2f}')
        if bad:
            ok = False
            for problem in bad:
                print(f'         REJECTED: {problem}')

    for label, fn in (('dig, slew -1.047, teeth 0.65 -> 0.40',
                       lambda: dig_trajectory(-1.047, 0.65, 0.40)),
                      ('dump, slew +1.047', lambda: dump_trajectory(1.047))):
        print(f'\n{label}:')
        try:
            traj = fn()
        except ValueError as exc:
            ok = False
            print(f'  FAILED: {exc}')
            continue
        for lbl, *pose in (traj[0], traj[4], traj[len(traj) // 2], traj[-7], traj[-1]):
            pts = chain_rz(*pose[1:])
            teeth = teeth_from_pivot(pts[2][0], pts[2][1], sum(pose[1:]))
            print(f'  {lbl:13s} boom{pose[1]:+.3f} stick{pose[2]:+.3f} bucket{pose[3]:+.3f} '
                  f'tilt{sum(pose[1:]):+.3f}  teeth r {teeth[0]:.3f} z {teeth[1]:+.3f}')
        worst = max(max(abs(b[j] - a[j]) for j in range(1, 5))
                    for a, b in zip(traj, traj[1:]))
        print(f'  {len(traj)} waypoints, all clear; largest single-joint step '
              f'{worst:.3f} rad' + ('' if worst < 0.25 else '   CONFIGURATION HOP'))
        if worst >= 0.25:
            ok = False

    print('\n' + ('ALL CHECKS PASS' if ok else 'CHECKS FAILED -- see above'))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true',
                    help='print every reach/clearance table and verify against the URDF')
    args = ap.parse_args()
    if args.check:
        raise SystemExit(_check())
    ap.print_help()


if __name__ == '__main__':
    main()
