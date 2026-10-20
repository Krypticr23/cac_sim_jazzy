#!/usr/bin/env python3
"""
Auto-labelled YOLO training images of the sim's rocks, for the backup obstacle
detector (yolo_obstacles.py). Off-the-shelf YOLO-World does not see these
boulders at all (2026-10-18: no 'rock' box on a frame with a boulder in it,
even at conf 0.01), so the sim needs its own weights to exercise the pipeline.
On the real robot the team's model, trained on real rocks, replaces them.

A free-flying copy of the RealSense (same intrinsics, 848x480, 87 deg) is
teleported around the world; the boulders' true poses come from the world, and
each image is labelled by projecting points on every boulder's surface and
keeping those the depth image agrees are visible. That handles boulders sunk
into the sand, cut by the frame edge, and hidden behind each other.

Run on a SEPARATE, headless world so it cannot disturb a mission:

    GZ_PARTITION=yolo ros2 launch ... (see below)
    gz sim -s -r worlds/competition.sdf            # with GZ_PARTITION=yolo
    python3 scripts/yolo_dataset.py --out ~/cac_ws/yolo_data --n 600

Adds --extra random boulders (gen_competition.boulder, so same look and
"random heights") for variety beyond the 9 of the schematic.
"""

import argparse
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A          # noqa: E402
import gen_competition as G       # noqa: E402

W, H, FX, CX, CY = 848, 480, 446.998, 424.0, 240.0
CAM_H = 0.80 + G.GRADE            # mast camera height above grade
WORLD = 'cac_arena'

CAM_SDF = f"""<sdf version="1.9"><model name="data_cam"><static>true</static>
<link name="link"><sensor name="cam" type="rgbd_camera"><update_rate>10</update_rate>
<always_on>true</always_on><topic>datacam</topic><camera><horizontal_fov>1.518</horizontal_fov>
<image><width>{W}</width><height>{H}</height><format>R8G8B8</format></image>
<lens><intrinsics><fx>{FX}</fx><fy>{FX}</fy><cx>{CX}</cx><cy>{CY}</cy><s>0</s></intrinsics></lens>
<clip><near>0.1</near><far>12</far></clip><depth_camera><clip><near>0.1</near><far>12</far></clip></depth_camera>
</camera></sensor></link></model></sdf>"""


def gz(*a, timeout=10):
    return subprocess.run(['gz', *a], capture_output=True, text=True, timeout=timeout).stdout


def spawn(name, sdf):
    with tempfile.NamedTemporaryFile('w', suffix=f'_{name}.sdf', delete=False) as f:
        f.write(sdf)
    out = gz('service', '-s', f'/world/{WORLD}/create', '--reqtype', 'gz.msgs.EntityFactory',
             '--reptype', 'gz.msgs.Boolean', '--timeout', '5000',
             '--req', f'sdf_filename: "{f.name}" name: "{name}"')
    return 'true' in out


def set_pose(name, x, y, z, roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    qw, qx = cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy
    qy, qz = cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy
    gz('service', '-s', f'/world/{WORLD}/set_pose', '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
       '--timeout', '3000', '--req',
       f'name: "{name}" position {{x: {x} y: {y} z: {z}}} orientation {{w: {qw} x: {qx} y: {qy} z: {qz}}}')


def boulders_from(sdf_text):
    """(name, (x, y, z), r) of every boulder model in an SDF string."""
    out = []
    for m in re.finditer(r'<model name="(boulder_[^"]+)">.*?<pose>([^<]+)</pose>.*?<radius>([0-9.]+)</radius>',
                         sdf_text, re.S):
        p = [float(v) for v in m.group(2).split()]
        out.append((m.group(1), tuple(p[:3]), float(m.group(3))))
    return out


def grab(node, after):
    """Next RGB + depth pair stamped after sim time `after`."""
    node.frames.clear()
    t0 = time.time()
    while time.time() - t0 < 10:
        rclpy.spin_once(node, timeout_sec=0.1)
        if 'rgb' in node.frames and 'depth' in node.frames:
            r, d = node.frames['rgb'], node.frames['depth']
            if min(r[0], d[0]) > after:
                return r[1], d[1]
    return None, None


def label(T, depth, boulders, rng):
    """YOLO boxes (cx, cy, w, h normalised) for the visible boulders."""
    R, t = T[:3, :3], T[:3, 3]
    boxes = []
    for _, c, r in boulders:
        if np.linalg.norm(np.array(c) - t) > 7.0:
            continue
        # points over the whole sphere; visibility decides what counts
        v = rng.normal(size=(600, 3))
        pts = np.array(c) + r * v / np.linalg.norm(v, axis=1, keepdims=True)
        pc = (pts - t) @ R             # world -> camera BODY (x fwd, y left, z up)
        zo = pc[:, 0]
        ok = zo > 0.15
        u = CX - FX * pc[ok, 1] / zo[ok]
        w = CY - FX * pc[ok, 2] / zo[ok]
        zo = zo[ok]
        inside = (u >= 0) & (u < W) & (w >= 0) & (w < H)
        u, w, zo = u[inside], w[inside], zo[inside]
        if len(u) == 0:
            continue
        d = depth[w.astype(int), u.astype(int)]
        vis = np.isfinite(d) & (np.abs(d - zo) < 0.04 + 0.01 * zo)
        if vis.sum() < 12:
            continue
        u, w = u[vis], w[vis]
        x0, x1, y0, y1 = u.min(), u.max(), w.min(), w.max()
        if (x1 - x0) < 6 or (y1 - y0) < 6:
            continue
        boxes.append(((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.expanduser('~/cac_ws/yolo_data'))
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--extra', type=int, default=30, help='random boulders added to the world')
    ap.add_argument('--extra-seed', type=int, default=1,
                    help='seed of the extra boulders; rerunning with the same one re-derives the boulders '
                         'already in the world (spawning them again just fails), so labels stay complete')
    ap.add_argument('--seed', type=int, default=1, help='viewpoint seed; also names the images')
    ap.add_argument('--cube-frac', type=float, default=0.0,
                    help='share of views aimed at sand cubes (hard negatives: the trained model '
                         'took the dig pile for rocks, 2026-10-20)')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    prng = random.Random(args.extra_seed)

    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    boulders = boulders_from(open(os.path.join(pkg, 'worlds', 'competition.sdf')).read())
    for i in range(args.extra):
        x, y = prng.uniform(0.3, 8.7), prng.uniform(0.3, 4.7)
        if math.hypot(x - A.COLUMN[0], y - A.COLUMN[1]) < 0.5:
            continue
        sdf = G.boulder(100 + i, x, y, prng.uniform(0.15, 0.20), prng)
        sdf = '<sdf version="1.9">' + sdf + '</sdf>'
        spawn(f'boulder_{100 + i}', sdf)       # fails harmlessly if already there
        boulders += boulders_from(sdf)
    spawn('data_cam', CAM_SDF)
    import loader_mission
    cube_xy = [c[:2] for c in loader_mission.read_world(WORLD)[1].values()]
    print(f'{len(cube_xy)} cubes to aim at', flush=True)
    print(f'{len(boulders)} boulders in the world', flush=True)

    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'labels', split), exist_ok=True)

    rclpy.init()
    node = Grabber()
    n_boxes = n_empty = 0
    for k in range(args.n):
        u = rng.random()
        if u < args.cube_frac and cube_xy:
            cx_, cy_ = cube_xy[rng.integers(len(cube_xy))]
            d, b = rng.uniform(0.8, 4.5), rng.uniform(-math.pi, math.pi)
            x, y = cx_ + d * math.cos(b), cy_ + d * math.sin(b)
            yaw = math.atan2(cy_ - y, cx_ - x) + rng.uniform(-0.5, 0.5)
        elif u < args.cube_frac + 0.8 * (1 - args.cube_frac):
            _, c, _ = boulders[rng.integers(len(boulders))]
            d, b = rng.uniform(0.7, 5.0), rng.uniform(-math.pi, math.pi)
            x, y = c[0] + d * math.cos(b), c[1] + d * math.sin(b)
            yaw = math.atan2(c[1] - y, c[0] - x) + rng.uniform(-0.6, 0.6)
        else:
            x, y = A.to_world(rng.uniform(0.3, 8.7), rng.uniform(0.3, 4.7))
            yaw = rng.uniform(-math.pi, math.pi)
        z, pitch = CAM_H + rng.uniform(-0.15, 0.15), 0.35 + rng.uniform(-0.12, 0.12)
        set_pose('data_cam', x, y, z, 0.0, pitch, yaw)
        rgb, depth = grab(node, node.sim_now() + 0.25)
        if rgb is None:
            print('no frame, skipping', flush=True)
            continue
        T = np.eye(4)
        cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        T[:3, :3] = np.array([[cy_ * cp, -sy_, cy_ * sp], [sy_ * cp, cy_, sy_ * sp], [-sp, 0, cp]])
        T[:3, 3] = (x, y, z)
        boxes = label(T, depth, boulders, rng)
        split = 'val' if k % 7 == 0 else 'train'
        name = f'{args.seed}_{k:05d}'
        cv2.imwrite(os.path.join(args.out, 'images', split, name + '.jpg'), rgb)
        with open(os.path.join(args.out, 'labels', split, name + '.txt'), 'w') as f:
            for bx in boxes:
                f.write('0 %.5f %.5f %.5f %.5f\n' % bx)
        n_boxes += len(boxes)
        n_empty += not boxes
        if k % 50 == 0:
            print(f'{k}/{args.n}: {n_boxes} boxes so far, {n_empty} images with none', flush=True)
    with open(os.path.join(args.out, 'data.yaml'), 'w') as f:
        f.write(f'path: {args.out}\ntrain: images/train\nval: images/val\nnames:\n  0: rock\n')
    print(f'done: {args.n} images, {n_boxes} rock boxes, {n_empty} images with none -> {args.out}')


import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402


class Grabber(Node):
    def __init__(self):
        super().__init__('yolo_dataset')
        self.bridge = CvBridge()
        self.frames = {}
        self.clock = 0.0
        self.create_subscription(Clock, '/clock', lambda m: setattr(self, 'clock', m.clock.sec + m.clock.nanosec * 1e-9), 10)
        self.create_subscription(Image, '/datacam/image', lambda m: self.keep('rgb', m, 'bgr8'), qos_profile_sensor_data)
        self.create_subscription(Image, '/datacam/depth_image', lambda m: self.keep('depth', m, 'passthrough'),
                                 qos_profile_sensor_data)

    def sim_now(self):
        return self.clock

    def keep(self, key, m, enc):
        img = self.bridge.imgmsg_to_cv2(m, enc)
        self.frames[key] = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                            img.astype(np.float32) if key == 'depth' else img)


if __name__ == '__main__':
    main()
