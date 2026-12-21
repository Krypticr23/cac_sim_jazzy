#!/usr/bin/env python3
"""
Complete half-seen boulders for the Nav2 planner.

RTAB-Map's grid (/map) holds what the depth camera and lidar have seen of a
boulder: usually only the face towards the rover. Two such faces leave a gap that
looks wider than it is, and Smac routes the rover into it; the controller then
stops with "collision ahead" once the backs come into view. 2026-12-20, dense
seed 2 (servo arm): the planned path ran between boulders at (4.43, 2.26) and
(4.73, 3.42), 0.81 m apart for a 0.94 m chassis.

So each boulder-sized blob of occupied cells is redrawn as a disc: its width
across the line of sight is taken as the boulder's diameter, and the disc is put
that radius BEHIND the blob's nearest point, away from the rover (the side not
seen yet). A boulder seen whole comes out as itself.

    in   /map                 nav_msgs/OccupancyGrid (RTAB-Map)
         TF map -> base_footprint (viewpoint), arena -> map (zones; optional)
    out  /boulder/grid        nav_msgs/OccupancyGrid, same geometry as /map,
                              0 everywhere except the discs (100). Transient local.

The global costmap reads it as a StaticLayer with use_maximum (nav.launch.py
boulder_fill:=true), which takes each grid WHOLE: a blob that changes or goes
(a map correction) leaves nothing stale behind.

Not drawn: blobs wider than --max-width (the pile, the berm, clutter), blobs in the
excavation zone (the pile is dug there and its cubes are no boulders) and in the
construction zone (dumped material).
"""

import math
import os
import sys

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy import ndimage
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A     # noqa: E402


def tf_matrix(t):
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


def complete_blobs(occ, res, ox, oy, view, max_width=0.55, r_min=0.10, r_max=0.21,
                   margin=0.0, keep=None):
    """occ: bool grid (rows y, cols x), cell (i, j) centre at (ox + (j+.5) res, oy + (i+.5) res).
    view: (x, y) the viewpoint in the grid's frame. keep(x, y) -> False skips a blob.
    Returns (discs [(cx, cy, r)], filled bool grid)."""
    lab, n = ndimage.label(occ, structure=np.ones((3, 3), bool))
    out = np.zeros_like(occ, dtype=bool)
    discs = []
    if n == 0:
        return discs, out
    sl = ndimage.find_objects(lab)
    H, W = occ.shape
    for k, s in enumerate(sl, start=1):
        ii, jj = np.nonzero(lab[s] == k)
        if len(ii) < 2:
            continue                                   # a lone cell: noise
        xs = ox + (jj + s[1].start + 0.5) * res
        ys = oy + (ii + s[0].start + 0.5) * res
        cx0, cy0 = xs.mean(), ys.mean()
        if keep is not None and not keep(cx0, cy0):
            continue
        ux, uy = cx0 - view[0], cy0 - view[1]
        d = math.hypot(ux, uy)
        if d < 1e-3:
            continue
        ux, uy = ux / d, uy / d
        along = xs * ux + ys * uy                      # depth along the line of sight
        across = -xs * uy + ys * ux
        width = across.max() - across.min() + res
        depth = along.max() - along.min() + res
        if max(width, depth) > max_width:
            continue                                   # not a boulder: pile, berm, clutter
        # a grid blob is about a cell wider than the rock it comes from (a cell is
        # occupied when any point falls in it): take that off. 2026-12-21, dense 2:
        # radii straight from the blob hit the 0.25 cap for 0.15-0.20 m boulders and
        # closed gaps the rover fits through
        r = min(r_max, max(r_min, (max(width, depth) - res) / 2))
        a_c = along.min() + r                          # nearest face + radius, away from the rover
        c_c = (across.max() + across.min()) / 2
        cx, cy = a_c * ux - c_c * uy, a_c * uy + c_c * ux
        rr = r + margin
        discs.append((cx, cy, r))
        j0, j1 = max(0, int((cx - rr - ox) / res)), min(W, int((cx + rr - ox) / res) + 2)
        i0, i1 = max(0, int((cy - rr - oy) / res)), min(H, int((cy + rr - oy) / res) + 2)
        if j0 >= j1 or i0 >= i1:
            continue
        gx = ox + (np.arange(j0, j1) + 0.5) * res
        gy = oy + (np.arange(i0, i1) + 0.5) * res
        out[i0:i1, j0:j1] |= (gx[None, :] - cx) ** 2 + (gy[:, None] - cy) ** 2 <= rr * rr
    return discs, out


class BoulderFill(Node):
    def __init__(self):
        super().__init__('boulder_fill')
        self.declare_parameter('max_width', 0.55)
        self.declare_parameter('robot_frame', 'base_footprint')
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, '/boulder/grid', latched)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        self.n_last = -1

    def keep_fn(self, frame):
        """(x, y) in the map frame -> False inside the excavation or construction zone.
        Without arena -> map yet (before the tag anchor), everything is kept."""
        try:
            T = np.linalg.inv(tf_matrix(self.tf.lookup_transform(frame, 'arena', Time()).transform))
        except TransformException:
            return None
        X0, cons = A.EXCAVATION_X0, A.CONSTRUCTION

        def keep(x, y):
            p = T @ np.array([x, y, 0.0, 1.0])
            if p[0] >= X0 - 0.2:
                return False
            if cons[0] <= p[0] <= cons[1] + 0.3 and cons[2] <= p[1] <= cons[3] + 0.3:
                return False
            return True
        return keep

    def on_map(self, m):
        md = m.info
        frame = m.header.frame_id or 'map'
        out = OccupancyGrid()
        out.header = m.header
        out.info = md
        grid = np.frombuffer(bytes(np.array(m.data, dtype=np.int8).tobytes()), dtype=np.int8)
        grid = grid.reshape(md.height, md.width)
        filled = np.zeros(grid.shape, dtype=bool)
        try:
            t = self.tf.lookup_transform(frame, self.get_parameter('robot_frame').value, Time())
            view = (t.transform.translation.x, t.transform.translation.y)
        except TransformException:
            view = None
        if view is not None:
            discs, filled = complete_blobs(grid >= 50, md.resolution, md.origin.position.x,
                                           md.origin.position.y, view,
                                           max_width=self.get_parameter('max_width').value,
                                           keep=self.keep_fn(frame))
            if len(discs) != self.n_last:
                self.n_last = len(discs)
                try:      # the log in arena coordinates, to compare with the layout
                    T = tf_matrix(self.tf.lookup_transform('arena', frame, Time()).transform)
                    pts = [(T @ np.array([x, y, 0.0, 1.0]))[:2] for x, y, _ in discs]
                    where = 'arena'
                except TransformException:
                    pts, where = [(x, y) for x, y, _ in discs], frame
                self.get_logger().info(f'{len(discs)} boulder discs ({where}): ' + ' '.join(
                    f'{p[0]:.2f},{p[1]:.2f},{d[2]:.2f}' for p, d in zip(pts, discs)))
        out.data = np.where(filled, 100, 0).astype(np.int8).ravel().tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    n = BoulderFill()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
