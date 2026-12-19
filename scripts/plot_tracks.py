#!/usr/bin/env python3
"""
One image of the rover's tracks over several finished sim runs: a top-down plan
of each arena (zones, berm target, boulders, craters, dig pile) with the TRUE
path (ground truth, evaluate_run's trace.csv) and the rover's OWN estimate of it.

    python3 scripts/plot_tracks.py ~/cac_runs/tracks3/random_101 ... --out tracks.png

Each run dir needs layout.json, trace.csv and result.json (autonomy.launch.py
evaluate:=true). The trace is 1 Hz.
"""

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import Circle, Rectangle    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arena_layout as A                            # noqa: E402

TRUE_C, EST_C = '#257de0', '#f47230'                # categorical slots 1, 2 (validated pair)
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
ZONE_FILL, BOULDER, CRATER = '#f2f2f2', '#4d4d4d', '#8c8c8c'


def load(run):
    lay = json.load(open(os.path.join(run, 'layout.json')))
    res = json.load(open(os.path.join(run, 'result.json')))
    tr = {'gt': [], 'est': []}
    for r in csv.DictReader(open(os.path.join(run, 'trace.csv'))):
        tr['gt'].append((float(r['gt_x']), float(r['gt_y'])))
        if r['est_x']:
            tr['est'].append((float(r['est_x']), float(r['est_y'])))
    return lay, res, tr


def zone(ax, box, label, **kw):
    x0, x1, y0, y1 = box
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=ZONE_FILL, edgecolor='#bdbdbd',
                           lw=1, zorder=0, **kw))
    ax.text(x0 + 0.06, y1 - 0.08, label, ha='left', va='top', fontsize=8, color=TEXT2, zorder=1)


def panel(ax, name, lay, res, tr):
    ax.add_patch(Rectangle((0, 0), A.ARENA_X, A.ARENA_Y, fill=False, edgecolor=TEXT2, lw=1.5, zorder=1))
    zone(ax, A.START, 'start')
    zone(ax, A.CONSTRUCTION, 'construction')
    zone(ax, (A.EXCAVATION_X0, A.ARENA_X, 0, A.ARENA_Y), 'excavation')
    b = A.BERM_TARGET
    ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, edgecolor=TEXT2,
                           lw=1, ls='--', zorder=1))
    ax.text((b[0] + b[1]) / 2, b[2] - 0.06, 'berm target', ha='center', va='top', fontsize=7, color=TEXT2)
    for c in lay['craters']:
        ax.add_patch(Circle((c['x'], c['y']), c['r'], facecolor='none', edgecolor=CRATER, lw=1.2,
                            ls=(0, (3, 2)), zorder=2))
    for o in lay['boulders']:
        ax.add_patch(Circle((o['x'], o['y']), o['r'], facecolor=BOULDER, edgecolor='white', lw=1, zorder=2))
    p = lay['pile']
    w, h = p['rows'] * 0.11, p['cols'] * 0.11       # spawn_cubes: rows along x, cols along y
    ax.add_patch(Rectangle((p['x'] - w / 2, p['y'] - h / 2), w, h, facecolor='#d9c9a3',
                           edgecolor='#a08a5a', hatch='////', lw=1, zorder=2))
    ax.text(p['x'], p['y'] + h / 2 + 0.06, 'pile', ha='center', va='bottom', fontsize=7, color=TEXT2)

    if tr['est']:
        ex, ey = zip(*tr['est'])
        ax.plot(ex, ey, color=EST_C, lw=2, ls=(0, (4, 2)), zorder=3, label="rover's estimate")
    gx, gy = zip(*tr['gt'])
    ax.plot(gx, gy, color=TRUE_C, lw=2, zorder=4, label='true path (ground truth)')
    ax.plot(gx[0], gy[0], 'o', ms=9, color=TRUE_C, mec='white', mew=2, zorder=5)
    ax.annotate('start', (gx[0], gy[0]), xytext=(6, 6), textcoords='offset points', fontsize=8, color=TEXT)
    ax.plot(gx[-1], gy[-1], 's', ms=8, color=TRUE_C, mec='white', mew=2, zorder=5)
    ax.annotate('end', (gx[-1], gy[-1]), xytext=(6, -12), textcoords='offset points', fontsize=8, color=TEXT)

    contacts = res['boulder_events'] + res['crater_events'] + res['wall_events']
    ax.set_title(f"{name}:  {res['final_state']}, {res['cycles']} cycle(s) in {res['mission_time_s']:.0f} s,  "
                 f"{contacts} contact(s),  position error p95 {res['loc_err_p95']:.2f} m",
                 loc='left', fontsize=10, color=TEXT)
    ax.set_xlim(-0.2, A.ARENA_X + 0.2)
    ax.set_ylim(-0.2, A.ARENA_Y + 0.2)
    ax.set_aspect('equal')
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, lw=0.6, zorder=-1)
    ax.set_xlabel('arena x, m (east)', fontsize=8, color=TEXT2)
    ax.set_ylabel('y, m (north)', fontsize=8, color=TEXT2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(len(a.runs), 1, figsize=(10, 5.6 * len(a.runs)), squeeze=False)
    for ax, run in zip(axes[:, 0], a.runs):
        panel(ax, os.path.basename(os.path.normpath(run)).replace('_', ' '), *load(run))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc='upper center', ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, 'grey discs: boulders   dashed circles: craters   dashed box: berm target   '
             'hatched: dig pile   ground truth sampled at 1 Hz', ha='center', fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.012, 1, 0.985))
    fig.savefig(a.out, dpi=130, facecolor='white')
    print(a.out)


if __name__ == '__main__':
    main()
