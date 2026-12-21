#!/usr/bin/env python3
"""
Blank every depth pixel that lands on or beyond the arena walls, so nothing
downstream can use the walls.

    python3 depth_wall_mask.py --ros-args -p use_sim_time:=true            # sim
    python3 depth_wall_mask.py --ros-args -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
        -p camera_info_topic:=/camera/camera/color/camera_info              # rover

THE WALL RULE (CAC 2027 PS, confirmed by the organisers 2026-12-21): "walls
cannot be used for mapping, autonomous navigation, or collision avoidance ...
teams must explain and prove during inspection that their autonomy sensors do
not use the walls". The camera sees the walls whenever it faces one. This node
sits between the camera and EVERY consumer of depth:

    camera depth --> depth_wall_mask --> /masked/depth --> RTAB-Map (grid AND visual
                                                           features: Vis/DepthAsMask and
                                                           Mem/DepthAsMask, both default
                                                           true, take no feature where
                                                           depth is invalid)
                                                       --> Nav2 obstacle / clearing clouds
                                                       --> crater detector, pile finder
                                                       --> safety_monitor camera slip check

Each pixel is put in the ARENA frame (tag anchor, arena -> map, through TF) and
kept only if it is more than `margin` m inside every wall line: its x in
(margin, ARENA_X - margin), y in (margin, ARENA_Y - margin). Anything at the
wall, on it or beyond it (spectators, the room) becomes invalid depth: NaN
for 32FC1, 0 for 16UC1. Obstacles within `margin` of a wall are not seen
either; the arena keep-out band (arena_keepout.py, drawn from the arena size,
not sensed) keeps the rover away from that strip anyway.

BEFORE THE FIRST TAG FIX there is no arena frame, so where the walls are is
unknown: no depth is published at all (publish_before_anchor:=false). The
rover only turns in place in the start zone during that time (the mission's
anchor phase), and the start zone has no obstacles by rule.

    /masked/depth           the masked depth image (same stamp, frame, encoding)
    /wall_mask/status       std_msgs/String JSON, 1 Hz: anchored, frames in/out,
                            masked fraction of valid pixels, ms per frame
"""

import json
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A     # noqa: E402


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def keep_mask(depth_m, rays_x, rays_y, R, t, lx, ly, margin):
    """True where the pixel's point (camera optical frame: rays * depth) lies, in the
    arena frame (R, t: arena <- camera), more than margin inside the lx x ly walls.
    Invalid depth (0 / NaN) is returned False."""
    ok = np.isfinite(depth_m) & (depth_m > 0)
    d = np.where(ok, depth_m, 0.0)
    x = d * (R[0, 0] * rays_x + R[0, 1] * rays_y + R[0, 2]) + t[0]
    y = d * (R[1, 0] * rays_x + R[1, 1] * rays_y + R[1, 2]) + t[1]
    return ok & (x > margin) & (x < lx - margin) & (y > margin) & (y < ly - margin)


class DepthWallMask(Node):
    def __init__(self):
        super().__init__('depth_wall_mask')
        g = lambda n, d: self.declare_parameter(n, d).value          # noqa: E731
        self.margin = float(g('margin', 0.30))
        self.arena_frame = g('arena_frame', 'arena')
        self.before_anchor = bool(g('publish_before_anchor', False))
        self.lx, self.ly = A.ARENA_X, A.ARENA_Y
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.K = None
        self.rays = None
        self.stats = {'in': 0, 'out': 0, 'dropped_no_anchor': 0, 'valid': 0, 'masked': 0, 'ms': 0.0}
        self.anchored = False
        self.pub = self.create_publisher(Image, g('out_topic', '/masked/depth'), 5)
        self.status = self.create_publisher(String, '/wall_mask/status', 5)
        self.create_subscription(CameraInfo, g('camera_info_topic', '/rgbd/camera_info'), self.on_info, 5)
        self.create_subscription(Image, g('depth_topic', '/rgbd/depth_image'), self.on_depth,
                                 qos_profile_sensor_data)
        self.create_timer(1.0, self.report)
        self.get_logger().info(f'masking depth beyond {self.lx} x {self.ly} m arena walls - '
                               f'{self.margin} m (nothing published until the tag anchor)')

    def on_info(self, m):
        if self.K is None:
            self.K = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)

    def _rays(self, w, h):
        fx, fy, cx, cy, iw, ih = self.K
        sx, sy = w / iw, h / ih            # depth at another resolution than the info
        if self.rays is None or self.rays[0].shape != (h, w):
            u = (np.arange(w, dtype=np.float32) + 0.5) / sx - 0.5
            v = (np.arange(h, dtype=np.float32) + 0.5) / sy - 0.5
            self.rays = (np.broadcast_to(((u - cx) / fx)[None, :], (h, w)).copy(),
                         np.broadcast_to(((v - cy) / fy)[:, None], (h, w)).copy())
        return self.rays

    def on_depth(self, m):
        self.stats['in'] += 1
        if self.K is None:
            return
        t0 = time.perf_counter()
        try:
            tr = self.tf.lookup_transform(self.arena_frame, m.header.frame_id, Time.from_msg(m.header.stamp))
        except TransformException:
            try:      # the anchor (arena -> map) may be newer than the frame: take the latest
                tr = self.tf.lookup_transform(self.arena_frame, m.header.frame_id, Time())
            except TransformException:
                tr = None
        if tr is None:
            if self.anchored:
                self.get_logger().warn('lost the arena frame: holding depth back')
            self.anchored = False
            if not self.before_anchor:
                self.stats['dropped_no_anchor'] += 1
                return
            self.pub.publish(m)
            self.stats['out'] += 1
            return
        if not self.anchored:
            self.get_logger().info('arena frame found: publishing wall-masked depth')
        self.anchored = True
        if m.encoding in ('32FC1',):
            depth = np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width]
            dm = depth
        elif m.encoding in ('16UC1', 'mono16'):
            depth = np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, :m.width]
            dm = depth.astype(np.float32) * 0.001
        else:
            self.get_logger().error(f'depth encoding {m.encoding} not handled', once=True)
            return
        q, p = tr.transform.rotation, tr.transform.translation
        R = quat_matrix(q.x, q.y, q.z, q.w)
        rx, ry = self._rays(m.width, m.height)
        keep = keep_mask(dm, rx, ry, R, (p.x, p.y, p.z), self.lx, self.ly, self.margin)
        valid = int(np.count_nonzero(np.isfinite(dm) & (dm > 0)))
        out = depth.copy()
        if out.dtype == np.float32:
            out[~keep] = np.nan
        else:
            out[~keep] = 0
        o = Image()
        o.header = m.header
        o.height, o.width, o.encoding, o.is_bigendian = m.height, m.width, m.encoding, m.is_bigendian
        o.step = m.width * out.itemsize
        o.data = out.tobytes()
        self.pub.publish(o)
        s = self.stats
        s['out'] += 1
        s['valid'] += valid
        s['masked'] += valid - int(np.count_nonzero(keep))
        s['ms'] += (time.perf_counter() - t0) * 1000

    def report(self):
        s = self.stats
        st = {'anchored': self.anchored, 'frames_in': s['in'], 'frames_out': s['out'],
              'dropped_no_anchor': s['dropped_no_anchor'],
              'masked_fraction': round(s['masked'] / s['valid'], 4) if s['valid'] else None,
              'ms_per_frame': round(s['ms'] / s['out'], 1) if s['out'] else None,
              'margin_m': self.margin, 'arena_m': [self.lx, self.ly]}
        self.status.publish(String(data=json.dumps(st)))


def main():
    rclpy.init()
    n = DepthWallMask()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
