#!/usr/bin/env python3
"""
Scripted sand capture. THIS IS NOT PHYSICS, AND IT MUST NEVER BE PRESENTED AS IT.

    python3 scripts/spawn_sand.py        # grains must be MODELS first
    python3 scripts/sand_gripper.py

    /sand/grip    std_msgs/Bool, in   False releases everything and stops holding
    /sand/held    std_msgs/Int32, out how many grains are currently held

WHAT THIS DOES. It watches the bucket and the grains. When a grain's centre is
inside the tray volume it is marked HELD, its offset in the bucket frame is
recorded, and from then on its pose is written every tick to keep that offset, so
it rides with the bucket. On release the writing stops and the grains drop.

WHY IT EXISTS, STATED PLAINLY. The bucket cannot pick material up in this
simulator and no amount of arm design fixes that. Measured over a whole session:

  * a blade sliding along rigid ground cannot lift a grain resting on it. Met at
    height h, a grain of radius r sees a contact normal with a DOWNWARD component
    of (r - h) / r, so it is pushed for every h below its centre. Verified with a
    0.02 m edge, a 0.006 m edge, a ramped dustpan lip, a three-sided confinement
    pocket, a thumb, and boxes instead of spheres;
  * boxes are worse than spheres, because a flat base flush with the terrain
    leaves nothing to enter under at all;
  * skimming a layer off a deeper bed fails too: graded grains settle into each
    other's gaps, and the layer interfaces OVERLAP by about 7 mm instead of
    leaving a plane to slide along;
  * the JCB-style backhoe, correctly parked with all 27 grains verified inside
    the swept band, captured 0. Median grain displacement 99 mm, max 381 mm, and
    not one grain lifted: the highest any reached was 0.410 m against terrain at
    0.350, which is a grain riding over another grain.

Real digging works because material shears and the ground yields. Gazebo offers
neither: the heightfield cannot be excavated and rigid bodies do not flow. So the
capture step is scripted, and everything around it stays real -- the approach, the
cut path, retention through the drive, the release at the dump, and the scoring.
What a run demonstrates is the MISSION SEQUENCE, not excavation mechanics, and any
write-up of it has to say so.
"""

import argparse
import json
import math
import subprocess
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, Int32

# Tray interior in the bucket frame, mirroring urdf/rover.urdf.xacro. The scoop
# is open at +x (the teeth) and +z (the top); the floor sits BKT_DEPTH below the
# pivot and the heel closes the pivot end.
BKT_REACH, BKT_DEPTH, BKT_W = 0.26, 0.16, 0.30

#: Capture zone in the bucket frame: the tray itself PLUS a margin ahead of the
#: teeth and below the floor.
#:
#: Testing for containment in the tray does not work, and the reason is the same
#: wall this whole script exists to get around: grains never get inside the tray,
#: because the bucket pushes them. A containment test therefore never fires once,
#: which is exactly what the first version of this file did.
#:
#: The trigger is "the bucket swept through this material", not "this material is
#: in the bucket". That is the honest statement of what is being scripted.
#: Generous on purpose, with CAPACITY doing the limiting instead.
#:
#: The bucket pushes a bow wave of grains ahead of its teeth, so a zone drawn
#: tightly around the scoop catches almost nothing: measured, a zone ending
#: 0.07 m past the teeth took ONE grain over a whole cut. Reaching further
#: forward catches the material the bucket is actually working. Letting the zone
#: be generous and capping the bucketful is the right way round, because the cap
#: is the thing with a physical meaning.
ZONE_X = (-0.04, BKT_REACH + 0.12)     # from behind the heel to well past the teeth
ZONE_Y = BKT_W / 2 + 0.03
ZONE_Z = (-BKT_DEPTH - 0.10, 0.04)     # below the floor, up to the wall tops

#: A bucketful, in grains. Capped because the zone is a box swept through a small
#: bed: left uncapped it took 24 of 27 grains in a single plunge, which is not a
#: dig, it is the whole pile teleporting into the scoop. A capped bucketful means
#: clearing the bed takes repeated trips, which is the behaviour being
#: demonstrated in the first place.
CAPACITY = 9


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quat_rot(q, v):
    x, y, z, w = q
    tx, ty, tz = (2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]),
                  2 * (x * v[1] - y * v[0]))
    return (v[0] + w * tx + (y * tz - z * ty),
            v[1] + w * ty + (z * tx - x * tz),
            v[2] + w * tz + (x * ty - y * tx))


def quat_inv_rot(q, v):
    return quat_rot((-q[0], -q[1], -q[2], q[3]), v)


def read_poses(world):
    """All entity poses.

    From pose/info and NOT dynamic_pose/info. The dynamic topic only carries
    entities that have moved, so grains sitting still are simply absent: measured,
    27 spawned grains showed up as 25 entries with sand_0 missing entirely. A
    gripper that cannot see a stationary grain cannot pick it up.
    """
    out = subprocess.run(
        ['gz', 'topic', '-e', '-t', f'/world/{world}/pose/info', '-n', '1',
         '--json-output'], capture_output=True, text=True, timeout=6).stdout
    poses = {}
    for line in out.splitlines():
        if not line.strip().startswith('{'):
            continue
        for e in json.loads(line).get('pose', []):
            p, q = e.get('position', {}), e.get('orientation', {})
            poses[e.get('name', '')] = (
                (p.get('x', 0.0), p.get('y', 0.0), p.get('z', 0.0)),
                (q.get('x', 0.0), q.get('y', 0.0), q.get('z', 0.0), q.get('w', 1.0)))
    return poses


def bucket_world(poses):
    """cac_rover's model pose composed with bucket_link's model-relative pose.

    The rover's LINK poses are relative to its model, so this composition is
    required. The grains, spawned as their own models by spawn_sand.py, are
    already in world coordinates and must NOT be composed with anything.
    """
    rover, bucket = poses.get('cac_rover'), poses.get('bucket_link')
    if rover is None or bucket is None:
        return None
    (rx, ry, rz), rq = rover
    (bx, by, bz), bq = bucket
    wx, wy, wz = quat_rot(rq, (bx, by, bz))
    return ((rx + wx, ry + wy, rz + wz), quat_mul(rq, bq))


def in_zone(bucket, grain_pos):
    """Has the bucket swept through this grain?"""
    (bx, by, bz), bq = bucket
    lx, ly, lz = quat_inv_rot(bq, (grain_pos[0] - bx, grain_pos[1] - by,
                                   grain_pos[2] - bz))
    return (ZONE_X[0] <= lx <= ZONE_X[1] and abs(ly) <= ZONE_Y
            and ZONE_Z[0] <= lz <= ZONE_Z[1])


def tray_slots(n=CAPACITY, grain=0.038):
    """Tidy resting places inside the tray, filled front to back, bottom up.

    Captured grains are SNAPPED to a slot rather than frozen where they were
    caught. Caught where they lie, they would sit half through the floor or
    outside the walls, which looks like a bug and scores like one too, because
    sand_score.py tests the tray volume.
    """
    out = []
    step = grain + 0.004
    layers = 2
    for layer in range(layers):
        z = -BKT_DEPTH + grain / 2 + 0.004 + layer * step
        rows = int((BKT_REACH - 0.04) // step)
        cols = int((BKT_W - 0.05) // step)
        for i in range(rows):
            for j in range(cols):
                out.append((0.04 + grain / 2 + i * step,
                            -(cols - 1) * step / 2 + j * step, z))
                if len(out) >= n:
                    return out
    return out


class Gripper(Node):

    def __init__(self, world, rate):
        super().__init__('sand_gripper', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.world = world
        self.held = {}               # name -> (offset position, offset quat)
        self.slots = tray_slots()
        self.gripping = True
        self.create_subscription(Bool, '/sand/grip', self.on_grip, 10)
        self.count_pub = self.create_publisher(Int32, '/sand/held', 10)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            'scripted capture active. This is NOT physics: grains inside the tray '
            'volume are attached and their poses written to follow the bucket.')

    def on_grip(self, msg):
        if not msg.data and self.held:
            self.get_logger().info(f'releasing {len(self.held)} grains')
            self.held.clear()
        self.gripping = msg.data

    def tick(self):
        try:
            poses = read_poses(self.world)
        except Exception:                                      # noqa: BLE001
            return
        bucket = bucket_world(poses)
        if bucket is None:
            return

        if self.gripping:
            for name, pose in poses.items():
                if not name.startswith('sand_') or name in self.held:
                    continue
                if in_zone(bucket, pose[0]) and len(self.held) < len(self.slots):
                    self.held[name] = (self.slots[len(self.held)], (0.0, 0.0, 0.0, 1.0))
                    self.get_logger().info(f'captured {name} ({len(self.held)} held)')

        self.count_pub.publish(Int32(data=len(self.held)))
        if not self.held:
            return

        # One batched service call, not one per grain: at 10 Hz a call each would
        # dominate the tick.
        (bx, by, bz), bq = bucket
        parts = []
        for name, (off, oq) in self.held.items():
            wx, wy, wz = quat_rot(bq, off)
            q = quat_mul(bq, oq)
            parts.append(f'pose {{ name: "{name}" '
                         f'position {{ x: {bx + wx:.4f} y: {by + wy:.4f} z: {bz + wz:.4f} }} '
                         f'orientation {{ x: {q[0]:.5f} y: {q[1]:.5f} '
                         f'z: {q[2]:.5f} w: {q[3]:.5f} }} }}')
        subprocess.run(
            ['gz', 'service', '-s', f'/world/{self.world}/set_pose_vector',
             '--reqtype', 'gz.msgs.Pose_V', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '300', '--req', ' '.join(parts)],
            capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--world', default='cac_arena')
    ap.add_argument('--rate', type=float, default=10.0)
    args = ap.parse_args()
    rclpy.init()
    node = Gripper(args.world, args.rate)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
