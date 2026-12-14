#!/usr/bin/env python3
"""
Publish the arena KEEP-OUT band as obstacle points for Nav2, in the arena frame.

The rulebook forbids using the walls for mapping, navigation or collision
avoidance (Autonomy Rules 3-4), and a wall ram costs 50 points (Robotic
Operations 6). So the walls are never sensed: this band is drawn from the
arena's published size (9 x 5 m, arena_layout.ARENA_X / ARENA_Y), placed in the
world through the marker anchor (arena -> map). Whether judges accept a virtual
boundary is worth asking at inspection; without one, staying off the walls
rests on localisation alone.

    /arena/keepout   sensor_msgs/PointCloud2, frame 'arena', points every
                     `spacing` m on lines from `outside` m beyond the wall line
                     to `band` m inside it

Beyond the line is lethal too, not only the band: outside the arena the maps are
UNKNOWN, which the planner may cross (allow_unknown), and a 0.10 m band alone was
not enough. 2026-12-13, crater_route seed 1: the planner's reverse legs and the
BackUp recovery walked the rover out over the NW corner, where it wedged.
"""

import os
import struct
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A     # noqa: E402


def band_points(lx, ly, band, spacing, z=0.10, outside=0.0):
    """Rectangles at d = -outside .. band from the wall line (negative = outside)."""
    pts = []
    n_out = int(round(outside / spacing))
    n_rows = max(1, int(round(band / spacing)) + 1)
    for r in range(-n_out, n_rows):
        d = r * spacing
        nx, ny = int(round((lx - 2 * d) / spacing)), int(round((ly - 2 * d) / spacing))
        for k in range(nx + 1):
            x = d + k * spacing
            pts += [(x, d, z), (x, ly - d, z)]
        for k in range(ny + 1):
            y = d + k * spacing
            pts += [(d, y, z), (lx - d, y, z)]
    return pts


class ArenaKeepout(Node):
    def __init__(self):
        super().__init__('arena_keepout')
        self.declare_parameter('frame', 'arena')
        self.declare_parameter('band', 0.10)      # m inside the wall line that is lethal
        self.declare_parameter('spacing', 0.05)
        self.declare_parameter('outside', 0.70)   # m beyond the wall line that is lethal too
        self.pub = self.create_publisher(PointCloud2, '/arena/keepout', 1)
        self.pts = band_points(A.ARENA_X, A.ARENA_Y, self.get_parameter('band').value,
                               self.get_parameter('spacing').value,
                               outside=self.get_parameter('outside').value)
        self.msg = self.make_msg()
        # Wall-clock timer, and the launch leaves use_sim_time off for this node: it
        # needs no sim time (stamp 0, below), and on sim time it would take every
        # /clock tick (~500 Hz) just to fire once a second.
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.create_timer(1.0, self.publish)
        self.get_logger().info(f'{len(self.pts)} keep-out points around the {A.ARENA_X} x {A.ARENA_Y} m arena')

    def publish(self):
        """Stamped with the latest time at which arena -> odom exists, so that BOTH
        costmaps can transform it: the global one (map) and the LOCAL one (odom), whose
        collision checks Nav2's BackUp and the controller use. Stamp 0 reached only the
        global costmap (measured 2026-12-13 with GetCostmap: outside cells all lethal
        in global, none in local), and BackUp walked the rover off the arena edge in
        0.3 m steps (crater_route seed 1). Stamp 0 is kept until that TF exists."""
        try:
            self.msg.header.stamp = self.tf.lookup_transform('odom', self.get_parameter('frame').value,
                                                             Time()).header.stamp
        except TransformException:
            pass
        self.pub.publish(self.msg)

    def make_msg(self):
        """The band never changes: build the message once."""
        m = PointCloud2()
        m.header.frame_id = self.get_parameter('frame').value
        # Stamp 0 = "use the latest transform". These points are fixed in the
        # arena frame, so the time is irrelevant, and stamped now() the LOCAL
        # costmap (odom frame) had to wait for map->odom at that instant, which
        # RTAB-Map publishes late: the points were dropped and the band never
        # reached the costmap Nav2's BackUp checks (2026-12-11, oversize seed 1:
        # BackUp reversed up the north wall and the rover flipped).
        m.header.stamp.sec, m.header.stamp.nanosec = 0, 0
        m.height, m.width = 1, len(self.pts)
        m.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                    for k, n in enumerate('xyz')]
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 12, 12 * len(self.pts), True
        m.data = b''.join(struct.pack('<fff', *p) for p in self.pts)
        return m


def main():
    rclpy.init()
    n = ArenaKeepout()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
