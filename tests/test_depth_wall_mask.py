"""depth_wall_mask.keep_mask: pixels on or past a wall are dropped, the rest kept."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import depth_wall_mask as M  # noqa: E402


def test_keep_mask_cuts_at_the_wall():
    # camera at arena (8.0, 2.5, 0.6) looking east (+x arena) along its optical z, level:
    # optical (x right, y down, z forward) -> arena (x fwd, y left, z up)
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    t = (8.0, 2.5, 0.6)
    rays_x = np.zeros((1, 4), np.float32)
    rays_y = np.zeros((1, 4), np.float32)
    depth = np.array([[0.5, 0.84, 0.86, 1.5]], np.float32)     # x 8.5, 8.84, 8.86, 9.5
    keep = M.keep_mask(depth, rays_x, rays_y, R, t, 9.0, 5.0, 0.15)
    assert keep.tolist() == [[True, True, False, False]]
    # invalid depth is never kept
    keep = M.keep_mask(np.array([[0.0, np.nan, 0.5, 0.5]], np.float32), rays_x, rays_y, R, t, 9.0, 5.0, 0.15)
    assert keep.tolist() == [[False, False, True, True]]


def test_keep_mask_side_wall_with_yaw():
    # camera at (4.5, 4.0) looking north (+y arena): north wall at y 5.0
    yaw = math.pi / 2
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    R = Rz @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    rays = np.zeros((1, 2), np.float32)
    keep = M.keep_mask(np.array([[0.8, 0.9]], np.float32), rays, rays, R, (4.5, 4.0, 0.6), 9.0, 5.0, 0.15)
    assert keep.tolist() == [[True, False]]
