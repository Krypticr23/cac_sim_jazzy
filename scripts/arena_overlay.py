#!/usr/bin/env python3
"""
Draw the rulebook ZONES on the map in RViz, so whoever places waypoints can see
where the starting, obstacle, excavation and construction zones and the berm
target are. /arena/zones, visualization_msgs/MarkerArray, latched.

    python3 scripts/arena_overlay.py --start 1.0 4.0 0     # arena x y deg of the start pose

Zones only, never obstacles: those are re-placed at random before every attempt
and the rulebook (Autonomy Rules 6) forbids loading their locations. The zones
are fixed by the schematic (scripts/arena_layout.py). The map frame is where
the rover started, so --start must be the start pose the judges drew; get it
wrong and every outline is wrong by the same amount.
"""

import argparse
import math

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

import arena_layout as A

# name, (xmin, xmax, ymin, ymax) in arena m, rgb
ZONES = [
    ('arena', (0.0, A.ARENA_X, 0.0, A.ARENA_Y), (0.8, 0.8, 0.8)),
    ('start', A.START, (0.2, 0.9, 0.2)),
    ('obstacle | excavation', (A.EXCAVATION_X0, A.EXCAVATION_X0, 0.0, A.ARENA_Y), (1.0, 0.6, 0.1)),
    ('construction', A.CONSTRUCTION, (0.3, 0.6, 1.0)),
    ('berm target', A.BERM_TARGET, (1.0, 0.2, 0.2)),
]
LABELS = [
    ('START', 1.0, 4.0), ('OBSTACLE ZONE', 4.5, 3.2), ('EXCAVATION ZONE', 8.25, 3.2),
    ('CONSTRUCTION', 1.0, 1.35), ('BERM TARGET', A.BERM_CENTRE[0], A.BERM_CENTRE[1]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', type=float, nargs=3, default=[1.0, 4.0, 0.0], metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--real', action='store_true', help='wall clock (real rover)')
    a, _ = ap.parse_known_args()        # tolerate --ros-args from a launch file
    sx, sy, syaw = a.start[0], a.start[1], math.radians(a.start[2])
    c, s = math.cos(syaw), math.sin(syaw)

    def to_map(x, y):
        dx, dy = x - sx, y - sy
        return Point(x=c * dx + s * dy, y=-s * dx + c * dy, z=0.02)

    rclpy.init()
    node = Node('arena_overlay', parameter_overrides=[
        rclpy.parameter.Parameter('use_sim_time', value=not a.real)])
    pub = node.create_publisher(MarkerArray, '/arena/zones',
                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    out = MarkerArray()
    for i, (name, (x0, x1, y0, y1), rgb) in enumerate(ZONES):
        m = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, id=i, ns='zones')
        m.header.frame_id = 'map'
        m.scale.x = 0.04
        m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 1.0)
        m.pose.orientation.w = 1.0
        m.points = [to_map(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        out.markers.append(m)
    for i, (text, x, y) in enumerate(LABELS):
        m = Marker(type=Marker.TEXT_VIEW_FACING, action=Marker.ADD, id=i, ns='labels', text=text)
        m.header.frame_id = 'map'
        m.scale.z = 0.25
        m.color.r = m.color.g = m.color.b = m.color.a = 1.0
        m.pose.position = to_map(x, y)
        m.pose.orientation.w = 1.0
        out.markers.append(m)
    pub.publish(out)
    node.get_logger().info(f'{len(out.markers)} zone markers on /arena/zones, start pose arena '
                           f'({sx:.2f}, {sy:.2f}, {a.start[2]:.0f} deg)')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
