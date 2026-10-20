#!/usr/bin/env python3
"""
Snapshot the occupancy grid RTAB-Map is publishing and score its coverage.

    python3 scripts/map_snapshot.py --out /tmp/map

Takes one message from /map, reports what fraction of the arena has actually
been observed, and writes a PGM plus a ground-truth-overlay PNG if matplotlib
is available.

FRAMES. /map is published in the map frame, which RTAB-Map anchors on the
rover's pose at startup -- NOT on the arena origin. With the default spawn that
is (1.0, 2.5) yaw 0, so arena = map + (1.0, 2.5). Pass --map-origin if you
spawned somewhere else. Getting this wrong makes a correct map look broken and
a broken one look plausible, so it is a flag rather than a guess.

COVERAGE. Reported against the 9 x 5 m arena footprint, split into observed
area INSIDE the arena and observed area OUTSIDE it. Outside area is pure error:
there is no ground out there to see, so any cell the map marks free beyond the
terrain edge is drift smearing one patch of sand across several places. A
single "percent observed" number hides that, and can exceed 100%.

Occupancy convention is the ROS one: -1 unknown, 0 free, 100 occupied.
"""

import argparse
import math

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy

ARENA_AREA = 9.0 * 5.0


class MapSnapshot(Node):
    def __init__(self):
        super().__init__('map_snapshot')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.grid = None
        # The map is latched; a volatile subscription can sit there forever.
        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                         history=QoSHistoryPolicy.KEEP_LAST)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)

    def on_map(self, msg):
        self.grid = msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/map')
    ap.add_argument('--map-origin', nargs=2, type=float, default=[2.05, -1.0],
                    metavar=('X', 'Y'),
                    help='arena coords of the map frame origin, i.e. the spawn pose')
    ap.add_argument('--track', default=None, help='ground truth CSV to overlay')
    ap.add_argument('--timeout', type=float, default=20.0)
    args = ap.parse_args()

    rclpy.init()
    node = MapSnapshot()
    import time
    end = time.time() + args.timeout
    while node.grid is None and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    if node.grid is None:
        print('no /map message; is rtabmap running and has it built a grid yet?')
        rclpy.shutdown()
        return

    g = node.grid
    res, w, h = g.info.resolution, g.info.width, g.info.height
    mx, my = args.map_origin
    ox = g.info.origin.position.x + mx
    oy = g.info.origin.position.y + my
    cells = list(g.data)
    free = sum(1 for c in cells if 0 <= c < 50)
    occ = sum(1 for c in cells if c >= 50)
    unknown = sum(1 for c in cells if c < 0)
    cell_area = res * res

    inside = outside = 0
    for i, c in enumerate(cells):
        if c < 0:
            continue
        cx = ox + (i % w + 0.5) * res
        cy = oy + (i // w + 0.5) * res
        if 0.0 <= cx <= 9.0 and 0.0 <= cy <= 5.0:
            inside += 1
        else:
            outside += 1

    print(f'grid        {w} x {h} cells at {res:.3f} m')
    print(f'extent      arena frame x {ox:.2f} .. {ox + w * res:.2f}'
          f'   y {oy:.2f} .. {oy + h * res:.2f}   (arena is 0..9, 0..5)')
    print(f'free        {free:7d} cells  {free * cell_area:6.2f} m^2')
    print(f'occupied    {occ:7d} cells  {occ * cell_area:6.2f} m^2')
    print(f'unknown     {unknown:7d} cells')
    print(f'observed    {(free + occ) * cell_area:6.2f} m^2 total')
    print(f'  inside    {inside * cell_area:6.2f} m^2  = {100.0 * inside * cell_area / ARENA_AREA:5.1f}%'
          f' of the {ARENA_AREA:.0f} m^2 arena')
    print(f'  outside   {outside * cell_area:6.2f} m^2  beyond the terrain edge, i.e. drift error')

    pgm = f'{args.out}.pgm'
    with open(pgm, 'wb') as f:
        f.write(f'P5\n{w} {h}\n255\n'.encode())
        # PGM is top-down, the grid is bottom-up
        for row in range(h - 1, -1, -1):
            f.write(bytes(127 if c < 0 else (255 if c < 50 else 0)
                          for c in cells[row * w:(row + 1) * w]))
    print(f'wrote       {pgm}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        a = np.array(cells, dtype=float).reshape(h, w)
        img = np.where(a < 0, 0.5, np.where(a < 50, 1.0, 0.0))
        fig, ax = plt.subplots(figsize=(11, 6.5))
        ax.imshow(img, cmap='gray', origin='lower',
                  extent=[ox, ox + w * res, oy, oy + h * res], vmin=0, vmax=1)
        for name, x, y, r in [('boulder_1', 2.60, 3.60, 0.18),
                              ('boulder_2', 4.10, 3.05, 0.23),
                              ('boulder_3', 4.55, 0.85, 0.20),
                              ('column', 4.50, 2.50, 0.13)]:
            ax.add_patch(plt.Circle((x, y), r, fill=False, color='tab:red', lw=1.5))
        ax.add_patch(plt.Rectangle((0, 0), 9, 5, fill=False, color='tab:blue',
                                   lw=1.5, ls='--', label='arena'))
        if args.track:
            import csv as _csv
            xs, ys = [], []
            for row in _csv.DictReader(open(args.track)):
                xs.append(float(row['x'])); ys.append(float(row['y']))
            ax.plot(xs, ys, color='tab:orange', lw=1.2, label='ground truth track')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        ax.set_title('RTAB-Map occupancy grid vs arena ground truth')
        ax.legend(loc='upper right')
        fig.tight_layout()
        fig.savefig(f'{args.out}.png', dpi=130)
        print(f'wrote       {args.out}.png')
    except ImportError as e:
        print(f'no PNG overlay ({e})')

    rclpy.shutdown()


if __name__ == '__main__':
    main()
