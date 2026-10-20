#!/usr/bin/env python3
"""
Generate a scoopable sand pile for the excavation demo.

    python3 scripts/gen_sand.py                  # default: beside waypoint B
    python3 scripts/gen_sand.py --at 2.07 0.61
    python3 scripts/gen_sand.py --chunks 40 --dry-run

Writes models/sand_pile/model.sdf, spawned at runtime by sim.launch.py when
given sand:=true. Like the route markers, it is NOT baked into cac_arena.sdf:
the arena file stays rule-legal and free of props.

WHY DISCRETE CHUNKS AND NOT SAND
================================
Gazebo has no granular material. Its solver is rigid-body, so real sand -- a
few million interacting grains with cohesion and angle of repose -- is simply
not available at any parameter setting. Pretending otherwise produces a demo
that looks convincing and teaches you nothing about a real bucket.

So this models sand as a pile of discrete chunks: spheres big enough for the
solver to handle stably and small enough that a bucketful is several of them.
That gets you the thing worth testing in sim -- does the mission sequence
work, does material stay in the bucket across a drive, does it all come out
at the dump -- while being honest that the granular mechanics are absent.

Consequences you should NOT read past:
  * Chunk count is not volume. Do not tune a real bucket from it.
  * There is no angle of repose. The pile holds its shape because the chunks
    are big and high-friction, not because sand behaves that way.
  * Real sand flows into the bucket as it is dragged. Chunks must be
    individually captured, so a scoop that would fill on the real arena may
    come up half empty here, and vice versa.

SIZING, WHICH IS THE PART THAT ACTUALLY MATTERS
===============================================
The bucket tray is 0.24 x 0.30 x 0.12 m internally. A chunk radius of 0.035
puts roughly 3 x 4 chunks on the tray floor in a single layer, so a full
bucket is a handful of chunks and a partial scoop is visibly partial. Going
much smaller makes the solver unstable and the chunks squirt out between the
tray walls and the floor; going much larger means one chunk fills the bucket
and "how full is it" stops being a question the sim can answer.

Restitution is zero and friction is high on purpose. Bouncy chunks leave the
bucket on the first bump, and the drive from the dig site to the dump point
crosses a heightmap with real relief.

But not TOO high: mu was 1.4 and is now 0.8. Dry sand on steel is around 0.5, so
1.4 was never defensible, and it works against the scoop: a chunk that cannot
slip at all is a chunk that gets bulldozed along in front of the cutting edge
instead of sliding up onto the floor. 0.8 still holds a load through a drive.
"""

import argparse
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
OUT = os.path.join(PKG, 'models', 'sand_pile', 'model.sdf')

# Obstacles to keep the pile clear of, from cac_arena.sdf. A pile dropped on a
# boulder scatters chunks across the arena on the first physics step.
#: Keep-outs, in the arena frame, which is CENTRED ON THE WORLD ORIGIN: the arena
#: spans x -4.5..4.5 and y -2.5..2.5. These mirror worlds/cac_arena.sdf.
OBSTACLES = [
    ('boulder_1', -1.90, 1.10, 0.18),
    ('boulder_2', -0.40, 0.55, 0.18),
    ('boulder_3', 0.05, -1.65, 0.18),
    ('support_column', 0.00, 0.00, 0.25),
]

ARENA_X = (-4.5, 4.5)
ARENA_Y = (-2.5, 2.5)


#: Bulk density of dry sand, kg/m3. Particle mass is derived from its volume and
#: this, rather than being a free parameter, so a bucketful weighs something
#: defensible instead of whatever number looked convenient.
SAND_DENSITY = 1600.0


def grain(index, x, y, z, size, yaw, tint):
    """One sand grain: a small randomly sized, randomly yawed box.

    BOXES, NOT SPHERES, AND SMALL ONES. The first version used 0.035 m spheres,
    which is 70 mm across: at that size a handful of them look like eggs in a nest
    rather than like sand, and the look is the least of it.

      * A sphere on flat ground ROLLS AWAY from a blade instead of being
        collected, and no edge geometry fixes that (see the normal-direction
        argument in backstop()). A box has to slide or tip, and friction then has
        something to work against.
      * A few large bodies have no bulk behaviour at all: no angle of repose, no
        confinement of one grain by its neighbours, nothing for a bucket to cut a
        face into. Many small ones do, approximately, and approximately is the
        whole game here.
      * Size variation and random yaw matter visually and mechanically: identical
        aligned cubes form an unnaturally regular lattice that shears in planes.

    Still not sand. There is no cohesion and the grains are 25 mm, so this is
    coarse gravel standing in for sand, and grain count is not volume. What it
    buys over the spheres is a bed that holds a slope and can be dug into.
    """
    volume = size ** 3
    mass = volume * SAND_DENSITY
    inertia = mass * (size ** 2 + size ** 2) / 12
    return f"""
    <link name="sand_{index}">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>
      <inertial>
        <mass>{mass:.5f}</mass>
        <inertia>
          <ixx>{inertia:.8f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{inertia:.8f}</iyy><iyz>0</iyz>
          <izz>{inertia:.8f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{size:.4f} {size:.4f} {size:.4f}</size></box></geometry>
        <surface>
          <friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction>
          <bounce><restitution_coefficient>0</restitution_coefficient></bounce>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><box><size>{size:.4f} {size:.4f} {size:.4f}</size></box></geometry>
        <material>
          <ambient>{tint[0]:.3f} {tint[1]:.3f} {tint[2]:.3f} 1</ambient>
          <diffuse>{tint[0] + 0.06:.3f} {tint[1] + 0.06:.3f} {tint[2] + 0.05:.3f} 1</diffuse>
          <specular>0.05 0.05 0.05 1</specular>
        </material>
      </visual>
    </link>"""


def grains_overlap(a, b):
    """Conservative separating-axis test for two yaw-rotated cubes.

    Yaw-only rotation keeps the vertical extent exactly the side length, so the z
    axis is an exact separating axis: no z overlap means no contact, whatever the
    yaw. In plane, each cube is bounded by its circumscribed circle of radius
    side*sqrt(2)/2, which is the worst case over all yaws.

    Treating the 3-D centre distance against the in-plane worst case instead, as a
    first version did, rejects every staggered cross-layer pair and makes a
    perfectly good bed unwritable.
    """
    (ax, ay, az, asz), (bx, by, bz, bsz) = a[:4], b[:4]
    if abs(az - bz) >= (asz + bsz) / 2:
        return False
    return math.hypot(ax - bx, ay - by) < (asz + bsz) * math.sqrt(2) / 2


def build_bed(px, py, yaw, swing, near, far, width, ground_z, n, seed,
              pitch=0.055, layer_pitch=0.043, size_range=(0.030, 0.038)):
    """Fill the arm's working window with a bed of grains the bucket can cut into.

    The bed is laid in the arm's own polar frame: `near` to `far` are radii from
    the SWING AXIS, so the near face lands exactly where the cutting edge enters.
    That matters because the usable window is small. The ground-level lip stroke is
    0.88 to 1.02 m and the ramp tip leads the lip by RAMP_LEAD, so a bed from about
    0.96 to 1.16 is what the bucket can actually work through.

    Returns a list of (x, y, z, size, yaw).
    """
    rng = random.Random(seed)
    radial = max(1, int(round((far - near) / pitch)))
    lateral = max(1, int(round(width / pitch)))
    layers = max(1, int(math.ceil(n / (radial * lateral))))
    placed = []
    for layer in range(layers):
        z = ground_z + layer_pitch * layer + size_range[1] / 2 + 0.002
        # Offset every other layer by half a pitch so the bed is not a lattice
        # that can shear along a clean plane.
        stagger = 0.5 * pitch if layer % 2 else 0.0
        for i in range(radial):
            for j in range(lateral):
                if len(placed) >= n:
                    return placed
                r = near + pitch * i + stagger
                offset = (j - (lateral - 1) / 2) * pitch
                bearing = yaw + swing + offset / r
                size = rng.uniform(*size_range)
                shade = rng.uniform(-0.04, 0.04)
                placed.append((
                    px + r * math.cos(bearing) + rng.uniform(-0.001, 0.001),
                    py + r * math.sin(bearing) + rng.uniform(-0.001, 0.001),
                    z, size, rng.uniform(0, math.pi / 2),
                    (0.76 + shade, 0.66 + shade, 0.47 + shade)))
    return placed


def chunk(index, x, y, z, radius, mass):
    """One sand chunk as its own link, free to move independently."""
    inertia = 0.4 * mass * radius * radius   # solid sphere, 2/5 m r^2
    return f"""
    <link name="sand_{index}">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>
      <inertial>
        <mass>{mass:.4f}</mass>
        <inertia>
          <ixx>{inertia:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{inertia:.6f}</iyy><iyz>0</iyz>
          <izz>{inertia:.6f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><sphere><radius>{radius:.4f}</radius></sphere></geometry>
        <surface>
          <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
          <bounce><restitution_coefficient>0</restitution_coefficient></bounce>
          <contact><ode><kp>1e6</kp><kd>100</kd></ode></contact>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><sphere><radius>{radius:.4f}</radius></sphere></geometry>
        <material>
          <ambient>0.76 0.65 0.44 1</ambient>
          <diffuse>0.82 0.71 0.49 1</diffuse>
          <specular>0.1 0.1 0.1 1</specular>
        </material>
      </visual>
    </link>"""


#: Chunks per layer, bottom upward. Four layers only, and deliberately so.
#: An earlier version derived the layer size from a formula that bottomed out
#: at one chunk per layer and then kept going, which turned 22 chunks into a
#: 0.6 m tower balanced on a point -- it looked like a pile in the numbers and
#: like a chimney in the world, and it would have collapsed on the first step.
#: A pile should get WIDER when you add material, not taller.
#: ONE LAYER, AND CHUNKS THAT DO NOT TOUCH. This started as four touching
#: layers and ended here after two measured failures, both worth keeping:
#:
#:   1. Touching rings with layers 1.7r apart left pairs interpenetrating at
#:      spawn. Gazebo resolves that with a very large impulse: the pile moved
#:      0.44 m sideways in seconds and 8 of 11 chunks were punched THROUGH the
#:      terrain collision, coming to rest stably 0.15 to 0.21 m BELOW a
#:      heightfield that reads 0.35 m there, held up by its underside. The one
#:      chunk never hit stayed bit-identical to its authored pose. Hence the
#:      overlap guard in overlap_report(), which refuses to write such a file.
#:   2. With the overlap removed, a touching RING is still unstable: measured
#:      over 60 s of sim time, a 7-chunk ring squeezed itself inward and climbed
#:      into a stable 0.53 m tower, chunk height rising monotonically around the
#:      ring from the one that happened not to move. Displacements were 0.27 to
#:      0.64 m. Mutually touching high-friction spheres in a closed ring have
#:      nowhere to go but up.
#:
#: A single layer of separated chunks has no stack to collapse and no ring to
#: squeeze, so it simply sits there. It is also what the bucket can actually
#: work: the tray walls are 0.12 m high and the ground-level lip stroke is only
#: 0.14 m, so anything taller than one chunk is above the mouth and outside the
#: stroke, and the bucket would shave the top off and leave a cone.
#:
#: This costs realism and the docstring above already says so: there is no angle
#: of repose here and chunk count is not volume. What it buys is a dig test that
#: measures the dig.
LAYERS = (6,)

#: Ring radius for `count` touching chunks of radius `r`: the chord between
#: neighbours is 2r, so the ring radius is r / sin(pi / count).
#:
#: WHY THIS CHANGED. The old spacing was `radius * 2.1 * (2.2 - 0.6 * layer)`,
#: which for 9 chunks put the bottom ring at 0.162 m when 9 touching chunks
#: need only 0.102 m. The pile was therefore 0.197 m in radius: a ring of
#: well-separated spheres rather than a heap, and -- the part that matters --
#: nearly 0.40 m across against a bucket whose ground-level lip stroke is
#: 0.14 m. One bite could not reach both sides of it no matter how the dig was
#: tuned. Touching rings give a 0.12 m pile that one or two bites can clear.
def ring_radius(count, r):
    if count <= 1:
        return 0.0
    return r / math.sin(math.pi / count)


#: Gap factor applied to every spacing. At 1.5 neighbours sit 1.5 diameters
#: apart and nothing is in contact at spawn, which is the point: see LAYERS.
#:
#: CHUNKS MUST NOT OVERLAP AT SPAWN, AND THIS IS NOT COSMETIC. The first version
#: of the touching-ring layout put neighbours exactly 2r apart and layers
#: 1.7r apart, which after rounding left several pairs interpenetrating. Gazebo
#: resolves a spawn overlap with a very large impulse, and measured on this
#: arena that threw the pile 0.44 m sideways within a couple of seconds and
#: punched 8 of 11 chunks THROUGH the terrain collision surface: they came to
#: rest stably 0.15 to 0.21 m BELOW a heightfield that reads 0.35 m there, held
#: up by its underside. The one chunk that was never hit stayed bit-identical to
#: its authored pose at the correct 0.386. A dig tested against that pile is
#: measuring nothing.
SPACING = 1.5

#: Vertical pitch between layers, in chunk radii. Over 2.0 so layers start with
#: clear air between them and settle by falling a few millimetres rather than by
#: being pushed apart.
LAYER_PITCH = 2.2


def build_pile(cx, cy, ground_z, n, radius, mass, seed):
    """Lay chunks in stacked rings so they start settled rather than raining."""
    rng = random.Random(seed)
    placed = []
    remaining = n

    # Anything beyond what the cone holds goes into extra rings around the
    # base, widening the footprint instead of raising the peak.
    capacities = list(LAYERS)
    overflow = max(0, n - sum(capacities))
    base_rings = []
    while overflow > 0:
        take = min(11, overflow)
        base_rings.append(take)
        overflow -= take

    for ring_index, count in enumerate(base_rings):
        ring_r = ring_radius(count, radius) * SPACING * (1.0 + 0.9 * (ring_index + 1))
        z = ground_z + radius * 1.02
        for i in range(count):
            a = 2 * math.pi * i / count + rng.uniform(-0.04, 0.04)
            placed.append((cx + ring_r * math.cos(a),
                           cy + ring_r * math.sin(a), z))
        remaining -= count

    for layer, capacity in enumerate(capacities):
        if remaining <= 0:
            break
        count = min(capacity, remaining)
        ring_r = ring_radius(count, radius) * SPACING
        z = ground_z + radius * (1.05 + LAYER_PITCH * layer)
        for i in range(count):
            if count == 1:
                px, py = cx, cy
            else:
                a = 2 * math.pi * i / count + rng.uniform(-0.04, 0.04)
                px = cx + ring_r * math.cos(a)
                py = cy + ring_r * math.sin(a)
            placed.append((px, py, z))
        remaining -= count
    return placed


#: Swing axis, base_link x. Mirrors PIVOT_X in scripts/arm_kinematics.py.
SWING_AXIS_X = 0.50


def work_point(x, y, yaw, swing, reach):
    """Where the bucket works, given where the rover is parked.

    The pile has to land inside the arm's ground-level lip stroke, which
    arm_kinematics.py reports as 0.88 to 1.02 m from the SWING AXIS -- not from
    base_link, and not from the marker. Placing it by eye relative to a waypoint
    is how an earlier attempt ended up with the pile 1.03 m from the arm mount
    against a 1.0 m reach, a failure only visible in a pose dump after the run.
    """
    px = x + SWING_AXIS_X * math.cos(yaw)
    py = y + SWING_AXIS_X * math.sin(yaw)
    return px + reach * math.cos(yaw + swing), py + reach * math.sin(yaw + swing)


def overlap_report(placed, radius):
    """Every pair closer than a diameter. Writing a pile with any is refused.

    The cheapest possible guard against the failure documented on SPACING: it is
    pure arithmetic on the generated file and it runs before the sim ever sees
    it, where the alternative was a 40 second launch and a pose dump.
    """
    bad = []
    for i, (x0, y0, z0) in enumerate(placed):
        for j, (x1, y1, z1) in enumerate(placed[i + 1:], start=i + 1):
            d = math.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2 + (z0 - z1) ** 2)
            if d < 2 * radius:
                bad.append((i, j, d))
    return bad


#: Tray mouth width, m. Mirrors bkt_w in urdf/rover.urdf.xacro.
TRAY_WIDTH = 0.30

#: Kept at zero now that the arm is a backhoe. On the old front-loader tray the
#: ramped cutting edge led the floor by 0.08 m, so material had to be placed
#: beyond it; the backhoe's teeth lead the floor too, but the bed now sits IN the
#: drag path rather than beyond it, so there is nothing to offset.
RAMP_LEAD = 0.0


def build_arc(px, py, yaw, swing, reach, ground_z, n, radius, rows=1,
              row_gap=0.08, arc_step=None):
    """Lay the chunks along the ARC the bucket lip actually sweeps.

    WHY NOT A ROUND PILE. The arm's ground-level lip stroke is 0.88 to 1.02 m
    from the swing axis: a 0.14 m annulus, and the tray mouth is 0.30 m wide. A
    round pile centred in that annulus necessarily puts most of its material
    INSIDE 0.88, where the lip can never reach; measured on a 0.28 m wide patch,
    3 of 6 chunks sat at 0.78 to 0.89 m and the bucket floor descended on top of
    them at entry instead of passing under them. Pressing material into the
    ground is the plough failure again, in a new costume.

    Laid along the arc instead, every chunk sits at a radius the lip sweeps and
    within the width the tray can hold, so one bite can take the lot. This is a
    statement about THIS arm: a 0.14 m stroke is short, and the material has to
    be presented to it.
    """
    placed = []
    per_row = max(1, n // rows)
    # Arc spacing. Clear of contact (a diameter is 2r) but tight enough that four
    # chunks still fit the tray mouth.
    step = arc_step if arc_step else 2.15 * radius
    for row in range(rows):
        r = reach + (row - (rows - 1) / 2) * row_gap
        count = per_row if row < rows - 1 else n - per_row * (rows - 1)
        half = (count - 1) / 2
        for i in range(count):
            offset = (i - half) * step
            if abs(offset) > TRAY_WIDTH / 2 - radius:
                raise SystemExit(
                    f'REFUSING: {count} chunks at {step:.3f} m spacing span '
                    f'{(count - 1) * step:.3f} m, wider than the {TRAY_WIDTH:.2f} m '
                    f'tray mouth can hold. Use fewer per row or more rows.')
            bearing = yaw + swing + offset / r     # offset along the arc
            placed.append((px + r * math.cos(bearing),
                           py + r * math.sin(bearing),
                           ground_z + radius * 1.05))
    return placed


def _kerb(name, x, y, z, yaw, size, mass=80.0):
    sx, sy, sz = size
    return f"""
    <link name="{name}">
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>
      <inertial>
        <mass>{mass:.1f}</mass>
        <inertia>
          <ixx>{mass * (sy ** 2 + sz ** 2) / 12:.4f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{mass * (sx ** 2 + sz ** 2) / 12:.4f}</iyy><iyz>0</iyz>
          <izz>{mass * (sx ** 2 + sy ** 2) / 12:.4f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        <surface>
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
          <bounce><restitution_coefficient>0</restitution_coefficient></bounce>
        </surface>
      </collision>
      <visual name="visual">
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        <material>
          <ambient>0.35 0.30 0.25 1</ambient>
          <diffuse>0.40 0.34 0.28 1</diffuse>
        </material>
      </visual>
    </link>"""


def backstop(px, py, yaw, swing, reach, ground_z, radius, width=0.34,
             thickness=0.05, height=0.05, mass=80.0):
    """A heavy three-sided pocket around the chunks, standing in for confinement.

    WHY THIS IS HERE, AND WHAT IT ADMITS. Measured with the bucket at the right
    depth (lip 12 mm off the terrain, confirmed against Gazebo to 1.5 mm) and a
    6 mm cutting edge, a row of chunks is still not captured: all four were
    pushed 0.11 to 0.29 m outward. The reason is not the trajectory and not the
    bucket. An isolated hard sphere resting on a hard plane, pushed by a blade
    below its centre, ROLLS AWAY, because rolling on a rigid flat surface is
    nearly free. It is a rigid-body fact, not a tuning problem.

    Real material does not do this. The front of a bank rides up into the bucket
    because it is confined by the material behind and around it, and because a
    real bucket cuts BELOW the resting plane into ground that yields. Gazebo gives
    neither: there is no bulk, and the heightfield cannot be excavated.

    So the confinement is modelled explicitly, as a kerb the chunks are pinned
    against while the blade slides under them. It is honest about being a
    stand-in, and it is the smallest one that makes the mechanism testable:
    everything else about the dig (depth, stroke, elbow continuity, pacing,
    retention through the carry, release at the dump) is then measuring the arm
    rather than measuring Gazebo's lack of a granular solver.

    THREE SIDES, NOT ONE. A far kerb alone was tried and measured: the chunks
    stopped running straight out and instead squirted sideways past the tray,
    ending up spread across 0.3 m of bearing with none captured. A sphere pinned
    between an advancing blade and a wall will go up only if it cannot go around,
    so the pocket has to close the sides too. That is also what a real excavation
    face looks like from the bucket's point of view: material ahead, undisturbed
    material either side, and an open side where the machine is.

    The side walls sit outside the tray's own width so the bucket can enter the
    pocket without striking them.

    Heavy rather than static because a link spawned inside a model cannot be
    fixed to the world; 80 kg will not budge under 0.12 kg chunks.
    """
    # Clear of the outermost chunk by `gap`, or it interpenetrates at spawn and
    # the pile explodes exactly as documented on SPACING. The overlap guard in
    # main() checks this pair too.
    # Clear of the RAMP's reach, not just the chunks: the cutting edge tip leads
    # the floor lip by 0.08 m, so at the end of a cut to lip 1.00 the tip is at
    # 1.08 and anything closer than that gets struck.
    gap = 0.012 + RAMP_LEAD
    bearing = yaw + swing
    z = ground_z + height / 2
    out = ''

    # Far wall, tangential, just beyond the outermost chunk.
    r = reach + radius + thickness / 2 + gap
    out += _kerb('backstop', px + r * math.cos(bearing), py + r * math.sin(bearing),
                 z, bearing, (thickness, width, height), mass)

    # Side walls, radial, outside the tray's own half width so the bucket can
    # enter the pocket between them.
    side_offset = TRAY_WIDTH / 2 + thickness / 2 + 0.02
    side_len = 0.18
    for sign, name in ((1, 'pocket_left'), (-1, 'pocket_right')):
        cx = px + reach * math.cos(bearing) + sign * side_offset * math.cos(bearing + math.pi / 2)
        cy = py + reach * math.sin(bearing) + sign * side_offset * math.sin(bearing + math.pi / 2)
        out += _kerb(name, cx, cy, z, bearing, (side_len, thickness, height), mass)
    return out


def clearance_report(cx, cy, spread):
    """Refuse to plant a pile on top of something solid."""
    problems = []
    for name, ox, oy, r in OBSTACLES:
        d = math.hypot(cx - ox, cy - oy)
        need = r + spread + 0.15
        flag = 'OK' if d >= need else 'TOO CLOSE'
        if flag != 'OK':
            problems.append((name, d, need))
        print(f'  {name:16s} {d:5.2f} m away, needs {need:4.2f} m   {flag}')
    if not (ARENA_X[0] + spread < cx < ARENA_X[1] - spread):
        problems.append(('arena x bound', cx, 0))
    if not (ARENA_Y[0] + spread < cy < ARENA_Y[1] - spread):
        problems.append(('arena y bound', cy, 0))
    return problems


def main():
    ap = argparse.ArgumentParser()
    # Default sits beside waypoint B (1.50, 1.30), offset along the left
    # normal of the A->B approach so the arm reaches it by slewing left
    # rather than digging through the marker post planted straight ahead.
    ap.add_argument('--at', nargs=2, type=float, default=[1.59, 0.40],
                    metavar=('X', 'Y'), help='dig site, arena frame')
    ap.add_argument('--ground-z', type=float, default=0.35,
                    help='terrain height there; sand rests on this')
    ap.add_argument('--from-pose', nargs=3, type=float, default=None,
                    metavar=('X', 'Y', 'YAW'),
                    help='place the pile where the arm works from this rover pose, '
                         'instead of at an absolute --at')
    ap.add_argument('--swing', type=float, default=-1.047,
                    help='arm slew used to reach the pile, rad (with --from-pose)')
    ap.add_argument('--reach', type=float, default=1.015,
                    help='distance from the swing axis, m. The ground-level lip stroke '
                         'is 0.88 to 1.02 and the ramp tip leads the lip by RAMP_LEAD, '
                         'so material belongs beyond lip_start + RAMP_LEAD: with a cut '
                         'from 0.90 the arc goes at about 1.015')
    ap.add_argument('--chunks', type=int, default=24,
                    help='grain count for the bed, or sphere count for arc/pile. '
                         'MEASURED COST on this machine, 30 s headless, same bed volume: '
                         '24 grains (0.030-0.038 m) RTF 0.323; 48 grains (0.026-0.032 m) '
                         'RTF 0.058; 90 grains (0.020-0.025 m) RTF 0.011 with the physics '
                         'effectively stalled. It is steeply nonlinear in contact count, '
                         'so grain size is NOT a slider you can turn up: finer sand buys '
                         'a sim that does not run.')
    ap.add_argument('--near', type=float, default=0.42,
                    help='bed near face, m from the swing axis. The backhoe DRAGS inward, '
                         'so the bed belongs in the drag path rather than beyond it: the '
                         'default cut runs the teeth from 0.65 in to 0.40, and the bed '
                         'fills that band so the whole cut is in material')
    ap.add_argument('--far', type=float, default=0.66)
    ap.add_argument('--bed-width', type=float, default=0.17,
                    help='narrower than the 0.30 m tray on purpose: at a fixed grain '
                         'budget a narrow bed is a DEEPER bed, and depth is what makes a '
                         'dig possible at all. The bucket cannot pick a grain off rigid '
                         'ground (nothing for the ramp to enter under it), but it can '
                         'skim a layer that is resting on other grains.')
    ap.add_argument('--layers', default=None,
                    help='override the layer sizes, e.g. "6" or "7,4". See LAYERS.')
    ap.add_argument('--spacing', type=float, default=None,
                    help='override SPACING, the neighbour gap in diameters')
    ap.add_argument('--layout', choices=('bed', 'pile', 'arc'), default='bed',
                    help='bed fills the arm working window with many small grains and is '
                         'the default; arc and pile are the older few-large-spheres '
                         'layouts, kept for comparison. See build_bed and grain')
    ap.add_argument('--rows', type=int, default=1,
                    help='radial rows. ONE is usually all that fits: the cut runs from '
                         'lip 0.90 to 1.00 and the chunks must start clear of the entry '
                         'point, which leaves 0.945 to 1.00 of usable radius, under one '
                         'chunk diameter')
    ap.add_argument('--arc-step', type=float, default=None)
    ap.add_argument('--backstop', action='store_true', default=True,
                    help='kerb beyond the chunks, standing in for the confinement that '
                         'bulk material would provide. See backstop(); without it an '
                         'isolated sphere simply rolls away from the cutting edge')
    ap.add_argument('--no-backstop', dest='backstop', action='store_false')
    ap.add_argument('--radius', type=float, default=0.035)
    ap.add_argument('--mass', type=float, default=0.12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    global LAYERS, SPACING
    if args.layers:
        LAYERS = tuple(int(v) for v in args.layers.split(','))
    if args.spacing:
        SPACING = args.spacing

    if args.layout in ('arc', 'bed') and args.from_pose is None:
        ap.error(f'--layout {args.layout} needs --from-pose: it is defined in the arm''s '
                 'own frame, by where the rover parks and how far the arm reaches')

    if args.from_pose is not None:
        cx, cy = work_point(*args.from_pose, args.swing, args.reach)
        print(f'dig site derived from rover pose '
              f'({args.from_pose[0]:.2f}, {args.from_pose[1]:.2f}, '
              f'yaw {args.from_pose[2]:+.3f}), slew {args.swing:+.3f}, '
              f'reach {args.reach:.3f} m from the swing axis')
    else:
        cx, cy = args.at
    spread = ring_radius(LAYERS[0], args.radius) * SPACING + args.radius

    print(f'sand pile at ({cx:.2f}, {cy:.2f}), {args.chunks} chunks of '
          f'r={args.radius} m, {args.mass} kg each '
          f'({args.chunks * args.mass:.2f} kg total)')
    print(f'pile radius about {spread:.2f} m\n')
    print('clearance:')
    problems = clearance_report(cx, cy, spread)
    if problems:
        print(f'\nREFUSING TO WRITE: {len(problems)} clearance problem(s)')
        for name, a, b in problems:
            print(f'  {name}: {a:.2f} against {b:.2f}')
        raise SystemExit(1)

    if args.layout == 'bed':
        x, y, yaw = args.from_pose
        px = x + SWING_AXIS_X * math.cos(yaw)
        py = y + SWING_AXIS_X * math.sin(yaw)
        grains = build_bed(px, py, yaw, args.swing, args.near, args.far,
                           args.bed_width, args.ground_z, args.chunks, args.seed)
        biggest = max(g[3] for g in grains)
        bad = [(i, j, math.dist(a[:3], b[:3])) for i, a in enumerate(grains)
               for j, b in enumerate(grains[i + 1:], start=i + 1)
               if grains_overlap(a, b)]
        print(f'bed: {len(grains)} grains, {args.near:.2f} to {args.far:.2f} m from the '
              f'swing axis, {args.bed_width:.2f} m wide, '
              f'sizes {min(g[3] for g in grains):.3f} to {biggest:.3f} m')
        print(f'total mass {sum(g[3] ** 3 * SAND_DENSITY for g in grains):.2f} kg, '
              f'closest pair {min(math.dist(a[:3], b[:3]) for i, a in enumerate(grains) for b in grains[i + 1:]):.4f} m')
        if bad:
            print(f'\nREFUSING TO WRITE: {len(bad)} pair(s) closer than a grain diagonal; '
                  'see SPACING for what a spawn overlap does here')
            for i, j, d in bad[:6]:
                print(f'  sand_{i} / sand_{j}: {d:.4f} m')
            raise SystemExit(1)
        links = ''.join(grain(i, *g) for i, g in enumerate(grains))
        sdf = f'''<?xml version="1.0" ?>
<!-- GENERATED by scripts/gen_sand.py. Do not hand-edit; re-run the script.
     Bed of {len(grains)} grains in the arm working window, seed {args.seed}. -->
<sdf version="1.9">
  <model name="sand_pile">
    <static>false</static>
    <self_collide>true</self_collide>{links}
  </model>
</sdf>
'''
        if args.dry_run:
            print('\n--dry-run: not written')
            return
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, 'w') as f:
            f.write(sdf)
        print(f'\nwrote {OUT}')
        return

    if args.layout == 'arc':
        x, y, yaw = args.from_pose
        px = x + SWING_AXIS_X * math.cos(yaw)
        py = y + SWING_AXIS_X * math.sin(yaw)
        placed = build_arc(px, py, yaw, args.swing, args.reach, args.ground_z,
                           args.chunks, args.radius, args.rows, arc_step=args.arc_step)
        print(f'arc layout: {args.rows} rows across the lip stroke, '
              f'{args.chunks} chunks, all within the {TRAY_WIDTH:.2f} m tray mouth')
    else:
        placed = build_pile(cx, cy, args.ground_z, args.chunks,
                            args.radius, args.mass, args.seed)
    print(f'\n{len(placed)} chunks, z from {min(p[2] for p in placed):.3f} '
          f'to {max(p[2] for p in placed):.3f}')

    overlaps = overlap_report(placed, args.radius)
    closest = min((math.dist(a, b) for i, a in enumerate(placed) for b in placed[i + 1:]),
                  default=float('inf'))
    print(f'closest pair {closest:.4f} m against a {2 * args.radius:.4f} m diameter')
    if overlaps:
        print(f'\nREFUSING TO WRITE: {len(overlaps)} overlapping pair(s) at spawn. '
              'Gazebo resolves these with a huge impulse that throws the pile and '
              'punches chunks through the terrain collision; see SPACING.')
        for i, j, d in overlaps[:8]:
            print(f'  sand_{i} / sand_{j}: {d:.4f} m apart')
        raise SystemExit(1)

    links = ''.join(chunk(i, x, y, z, args.radius, args.mass)
                    for i, (x, y, z) in enumerate(placed))
    if args.backstop and args.layout == 'arc':
        x, y, yaw = args.from_pose
        links += backstop(x + SWING_AXIS_X * math.cos(yaw),
                          y + SWING_AXIS_X * math.sin(yaw),
                          yaw, args.swing, args.reach, args.ground_z, args.radius)
        stop_r = args.reach + args.radius + 0.025 + 0.012 + RAMP_LEAD
        print(f'backstop kerb centred at reach {stop_r:.3f} m, inner face '
              f'{stop_r - 0.025:.3f} m, {stop_r - 0.025 - args.reach - args.radius:.3f} m '
              f'clear of the outermost chunk; confines them against the cutting edge')
        if stop_r - 0.025 <= args.reach + args.radius:
            raise SystemExit('REFUSING TO WRITE: the backstop overlaps the chunks')
        print(f'pocket side walls at +-{TRAY_WIDTH / 2 + 0.045:.3f} m laterally, '
              f'clear of the {TRAY_WIDTH:.2f} m tray')
    # Each chunk is its own link with no joints, so they are independent
    # rigid bodies inside one model. self_collide is what lets them rest on
    # each other instead of interpenetrating into a single heap.
    sdf = f"""<?xml version="1.0" ?>
<!-- GENERATED by scripts/gen_sand.py. Do not hand-edit; re-run the script.
     Dig site ({cx:.2f}, {cy:.2f}), {len(placed)} chunks, seed {args.seed}. -->
<sdf version="1.9">
  <model name="sand_pile">
    <static>false</static>
    <self_collide>true</self_collide>{links}
  </model>
</sdf>
"""
    if args.dry_run:
        print('\n--dry-run: not written')
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        f.write(sdf)
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
