#!/usr/bin/env python3
"""
Find CRATERS (negative obstacles) in the RealSense depth cloud and hand them to
Nav2 as obstacle points.

A planar lidar cannot see a hole, and RTAB-Map's grid splits ground from
obstacle by surface normals, which marks a bowl's steep far wall at best (the
README's "craters are not mapped by either sensor"). The rulebook makes craters
"not traversable" and charges 30 points per crossing, so they get their own
detector:

  1. /nav/rgb_cloud (nav.launch.py: decimated from the depth image in C++) ->
     base_footprint;
  2. least-squares ground plane through the points 0.4-2.4 m ahead within
     +-0.10 m of the base plane, iterated once without outliers (absorbs the
     chassis pitching on the sand);
  3. points more than depth_thresh BELOW that plane, in range, -> 5 cm cells in
     the map frame;
  4. OCCLUSION SHADOW: from the approach side the camera sees only a bowl's far
     wall; the near slope drops behind the rim. Each below-plane cell therefore
     also marks the cells between it and the camera that this frame did NOT see,
     up to shadow_max (a crater's width), stopping at the first cell seen as
     level ground. Cells it did see as ground are never marked;
  5. a cell is confirmed after hits in confirm_frames frames, and then kept
     (craters do not move; LiDAR rays over a hole must never clear it).

    /crater/points   sensor_msgs/PointCloud2, map frame, one point per confirmed
                     cell at z = 0.10 (marking source for the costmaps)
    /crater/status   std_msgs/String JSON: frames, cells, plane residual

Before the SLAM map exists there is no map frame; cells are then kept in odom
and moved into map with the first map -> odom.
"""

import json
import math
import os
import sys
import struct

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A        # noqa: E402


def tf_matrix(t):
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return M


def cloud_xyz(msg, step):
    """Nx3 float array from a PointCloud2 with float32 x, y, z, every step-th point."""
    off = {f.name: f.offset for f in msg.fields}
    n = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)[::step]
    xyz = np.empty((raw.shape[0], 3), dtype=np.float32)
    for k, name in enumerate('xyz'):
        xyz[:, k] = raw[:, off[name]:off[name] + 4].copy().view(np.float32).ravel()
    return xyz[np.isfinite(xyz).all(axis=1)]


def fit_plane(p):
    """z = a x + b y + c, least squares; returns (a, b, c)."""
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
    return sol


def fit_ground(p, thresh=0.015, iters=60, rng=np.random.default_rng(0)):
    """Robust ground plane (a, b, c): RANSAC over 3-point planes, then least squares on
    the best inlier set. A plain least-squares fit is dragged up by anything raised in
    view -- the dig pile's bottom layer of 0.10 m cubes sits inside the +-0.10 m band --
    and the real ground then reads as 'below the plane' (2026-12-10, random seed 1: 1200
    false crater cells in one frame while the rover faced the pile)."""
    if len(p) < 3:
        return fit_plane(p)
    best, best_n = None, -1
    for _ in range(iters):
        q = p[rng.choice(len(p), 3, replace=False)]
        try:
            a, b, c = np.linalg.solve(np.c_[q[:, 0], q[:, 1], np.ones(3)], q[:, 2])
        except np.linalg.LinAlgError:
            continue
        if abs(a) > 0.35 or abs(b) > 0.35:        # steeper than ~19 deg: not the ground
            continue
        n = int((np.abs(p[:, 2] - (a * p[:, 0] + b * p[:, 1] + c)) < thresh).sum())
        if n > best_n:
            best, best_n = (a, b, c), n
    if best is None:
        return fit_plane(p)
    a, b, c = best
    inl = np.abs(p[:, 2] - (a * p[:, 0] + b * p[:, 1] + c)) < thresh
    return fit_plane(p[inl]) if inl.sum() >= 3 else best


def cloud_frame(msg, gz_points=False):
    """The frame the cloud's DATA are in. Only Gazebo's own /rgbd/points needs this:
    clouds made from the depth image (/nav/rgb_cloud) really are in the optical frame
    and are returned as stamped. Gazebo's RGBD camera writes its points in the
    sensor-link convention (x forward, z up) but stamps them with the camera's single
    gz_frame_id, camera_optical_frame (z forward), which is right only for the images.
    Measured 2026-12-10: x 0.6..7.4 m (range), z -0.6..2.2 m (height). Taken at its
    word, every point is rotated: the pile and the craters landed metres to the side."""
    f = msg.header.frame_id
    if not gz_points:
        return f
    return f[:-len('_optical_frame')] + '_link' if f.endswith('_optical_frame') else f


class CraterDetector(Node):
    def __init__(self):
        super().__init__('crater_detector')
        p = self.declare_parameter
        # /nav/rgb_cloud is ~25k points; Gazebo's /rgbd/points (~400k, sim only, and
        # off in the bridge unless sim.launch.py rgbd_points:=true) wants point_step 7
        p('cloud_topic', '/nav/rgb_cloud')
        p('base_frame', 'base_footprint')
        p('map_frame', 'map')
        p('odom_frame', 'odom')
        p('point_step', 1)              # use every n-th point
        p('min_range', 0.40)
        p('max_range', 2.4)
        p('half_width', 1.6)            # m either side of the rover
        p('depth_thresh', 0.03)         # m below the fitted ground plane
        p('cell', 0.05)
        p('confirm_frames', 2)
        p('shadow_max', 0.45)
        p('rate', 5.0)                  # Hz, frames processed at most
        p('max_below_frac', 0.20)       # skip a frame with more of its view than this below the plane
        p('arena_frame', 'arena')       # cells outside the arena (minus edge_margin) are dropped
        p('edge_margin', 0.10)
        g = lambda n: self.get_parameter(n).value     # noqa: E731
        self.base, self.map, self.odom = g('base_frame'), g('map_frame'), g('odom_frame')
        self.cell = g('cell')
        self.gz_points = g('cloud_topic') == '/rgbd/points'
        self.hits = {}                  # (i, j) in the current frame of reference -> frames seen
        self.confirmed = set()
        self.ref = self.odom            # frame the cell keys are in until map exists
        self.frames = 0
        self.skipped = 0
        self.inside = self.inside_arena
        self.last_t = 0.0
        self.last_info = {}
        self.tf = Buffer(cache_time=Duration(seconds=20))
        self.tfl = TransformListener(self.tf, None, spin_thread=True)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(PointCloud2, '/crater/points', latched)
        self.status = self.create_publisher(String, '/crater/status', 10)
        self.create_subscription(PointCloud2, g('cloud_topic'), self.on_cloud, qos_profile_sensor_data)
        # /crater/pause (latched Bool): no new cells while True. The mission pauses it for
        # each dig, as it pauses RTAB-Map: the rover stands pitched 10-16 deg into the pile
        # with the collector in view, and the dug lane is below grade by design.
        # 2026-12-21, servo slalom 2: a false crater cell at the rover's rear corner after
        # the dig refused the back-off off the pile, and the carry never started.
        self.paused = False
        self.create_subscription(Bool, '/crater/pause', self.on_pause, latched)
        self.create_timer(0.5, self.publish)

    def lookup(self, target, source, stamp):
        return tf_matrix(self.tf.lookup_transform(target, source, stamp, timeout=Duration(seconds=0.1)).transform)

    def maybe_move_to_map(self, stamp):
        """Once map -> odom exists, re-key the odom cells into map."""
        if self.ref == self.map:
            return True
        try:
            M = self.lookup(self.map, self.odom, Time())
        except TransformException:
            return False
        moved_hits, moved_conf = {}, set()
        for (i, j), n in self.hits.items():
            q = M @ np.array([(i + 0.5) * self.cell, (j + 0.5) * self.cell, 0, 1])
            moved_hits[(int(math.floor(q[0] / self.cell)), int(math.floor(q[1] / self.cell)))] = n
        for (i, j) in self.confirmed:
            q = M @ np.array([(i + 0.5) * self.cell, (j + 0.5) * self.cell, 0, 1])
            moved_conf.add((int(math.floor(q[0] / self.cell)), int(math.floor(q[1] / self.cell))))
        self.hits, self.confirmed, self.ref = moved_hits, moved_conf, self.map
        self.get_logger().info(f'map frame available: moved {len(moved_conf)} confirmed cells into it')
        return True

    def inside_arena(self, T_bc, stamp, pts_base):
        """Mask of base-frame points inside the arena (arena frame, minus edge_margin),
        or None before the arena frame exists. Past the heightmap's edge the ground
        drops away and every point there is 'below the plane'."""
        try:
            T_ab = self.lookup(self.get_parameter('arena_frame').value, self.base, stamp)
        except TransformException:
            return None
        pa = (T_ab[:3, :3] @ pts_base.T).T + T_ab[:3, 3]
        m = self.get_parameter('edge_margin').value
        return (pa[:, 0] > m) & (pa[:, 0] < A.ARENA_X - m) & (pa[:, 1] > m) & (pa[:, 1] < A.ARENA_Y - m)

    def on_pause(self, m):
        if bool(m.data) != self.paused:
            self.get_logger().info('paused (dig)' if m.data else 'resumed')
        self.paused = bool(m.data)

    def on_cloud(self, msg):
        if self.paused:
            return
        g = lambda n: self.get_parameter(n).value     # noqa: E731
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_t < 1.0 / g('rate'):
            return
        self.last_t = now
        stamp = Time.from_msg(msg.header.stamp)
        self.maybe_move_to_map(stamp)
        try:
            T_bc = self.lookup(self.base, cloud_frame(msg, self.gz_points), stamp)
            T_rb = self.lookup(self.ref, self.base, stamp)
        except TransformException as e:
            self.last_info = {'tf_error': str(e)[:80]}
            return
        pc = cloud_xyz(msg, g('point_step'))
        pb = (T_bc[:3, :3] @ pc.T).T + T_bc[:3, 3]
        x, y = pb[:, 0], pb[:, 1]
        roi = (x > g('min_range')) & (x < g('max_range')) & (np.abs(y) < g('half_width'))
        pb = pb[roi]
        if len(pb) < 200:
            return
        near = pb[np.abs(pb[:, 2]) < 0.10]
        if len(near) < 150:
            return
        a, b, c = fit_ground(near)
        res = near[:, 2] - (a * near[:, 0] + b * near[:, 1] + c)
        dz = pb[:, 2] - (a * pb[:, 0] + b * pb[:, 1] + c)
        below = pb[dz < -g('depth_thresh')]
        if len(below) > g('max_below_frac') * len(pb):
            # a crater fills a small part of a 2 x 3 m view; most of it 'below the ground'
            # means the plane is wrong (or the rover is tipped), not a hole
            self.skipped += 1
            self.last_info = {'skipped': 'below fraction', 'below': int(len(below)), 'roi': int(len(pb))}
            return
        if self.inside is not None:
            inside = self.inside(T_bc, stamp, below)
            if inside is not None:
                below = below[inside]
        ground = pb[np.abs(dz) < 0.015]
        cs = self.cell
        # cells in the base frame first (the shadow is a ray towards the camera)
        cam_xy = T_bc[:2, 3]

        def keys(pts):
            return set(map(tuple, np.floor(pts[:, :2] / cs).astype(int)))
        seen_ground = keys(ground)
        marked = keys(below)
        shadow = set()
        for (i, j) in marked:
            px, py = (i + 0.5) * cs, (j + 0.5) * cs
            dx, dy = cam_xy[0] - px, cam_xy[1] - py
            dist = math.hypot(dx, dy)
            steps = int(min(g('shadow_max'), max(0.0, dist - g('min_range'))) / (cs / 2))
            for k in range(1, steps + 1):
                qx, qy = px + dx / dist * k * cs / 2, py + dy / dist * k * cs / 2
                key = (int(math.floor(qx / cs)), int(math.floor(qy / cs)))
                if key in seen_ground:
                    break
                if key not in marked:
                    shadow.add(key)
        frame_cells = marked | shadow
        # base cells -> reference frame cells
        if frame_cells:
            arr = np.array([[(i + 0.5) * cs, (j + 0.5) * cs, 0.0, 1.0] for i, j in frame_cells])
            ref_pts = (T_rb @ arr.T).T
            for kk in set(map(tuple, np.floor(ref_pts[:, :2] / cs).astype(int))):
                self.hits[kk] = self.hits.get(kk, 0) + 1
                if self.hits[kk] >= g('confirm_frames'):
                    self.confirmed.add(kk)
        self.frames += 1
        self.last_info = {'below': int(len(below)), 'shadow': len(shadow),
                          'plane_resid': round(float(np.std(res)), 4),
                          'pitch_deg': round(math.degrees(math.atan(a)), 2)}

    def publish(self):
        cs = self.cell
        pts = [((i + 0.5) * cs, (j + 0.5) * cs, 0.10) for i, j in self.confirmed]
        m = PointCloud2()
        m.header.frame_id = self.ref
        # Stamped with the latest time at which ref -> odom exists. The points are
        # fixed in their frame, so any time will do, but it must be one TF can
        # answer: stamped now() the LOCAL costmap (odom) waited for a map->odom that
        # RTAB-Map publishes late and dropped them, and stamp 0 reached only the
        # global costmap (measured 2026-12-13, see arena_keepout.py). Stamp 0 is
        # the fallback until that TF exists.
        m.header.stamp.sec, m.header.stamp.nanosec = 0, 0
        if self.ref != self.odom:
            try:
                m.header.stamp = self.tf.lookup_transform(self.odom, self.ref, Time()).header.stamp
            except TransformException:
                pass
        m.height, m.width = 1, len(pts)
        m.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                    for k, n in enumerate('xyz')]
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 12, 12 * len(pts), True
        m.data = b''.join(struct.pack('<fff', *p) for p in pts)
        self.pub.publish(m)
        self.status.publish(String(data=json.dumps({'frames': self.frames, 'confirmed': len(self.confirmed),
                                                    'frame': self.ref, **self.last_info})))


def main():
    rclpy.init()
    n = CraterDetector()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
