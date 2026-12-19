#!/usr/bin/env python3
"""
Report on one logged run (run_logger.py): what happened, where time went, what went wrong.

    python3 scripts/run_report.py ~/cac_runs/real/2026-12-20_1430      # prints, writes report.md

No ROS needed: it reads RUN_DIR/log.jsonl (and power.csv from jetson_power_log.py
if it is there). Sections:
  outcome       final state, cycles done, mission time, time left in the 600 s
  phases        time per mission state, and per cycle
  recoveries    Nav2 attempts that failed, safety stops, back-offs, re-sent goals
  safety        stuck / tilt events, map and anchor jumps
  localisation  tag fixes over the run, longest gap, and how far the fused pose
                was from what the tags alone said (median / 95 % / max): the
                error proxy when there is no ground truth
  path          distance driven (estimated)
"""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else None


def load(run_dir):
    recs = []
    with open(os.path.join(run_dir, 'log.jsonl')) as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass                     # a line cut by a power loss
    return recs


def report(run_dir):
    recs = load(run_dir)
    by = defaultdict(list)
    for r in recs:
        by[r['k']].append(r)
    out = [f'# Run report: {os.path.basename(os.path.abspath(run_dir))}', '']
    t0 = recs[0]['t'] if recs else 0
    t_end = recs[-1]['t'] if recs else 0

    # ---- mission events, deduplicated (each status repeats the last 40)
    events, seen = [], set()
    last = None
    for r in by['mission']:
        last = r['data']
        for e in r['data'].get('events', []):
            k = tuple(e)
            if k not in seen:
                seen.add(k)
                events.append(e)
    events.sort(key=lambda e: e[1])
    out.append('## Outcome')
    if last:
        out.append(f'- final state **{last.get("state")}**, cycles done **{last.get("cycles_done")}**, '
                   f'mission time {last.get("t")} s (of 600)')
    else:
        out.append('- no /mission/status was logged (mission not running?)')
    out.append(f'- log covers {t_end - t0:.0f} s; {len(events)} mission events')

    # ---- phases
    states = [(e[1], e[2]) for e in events if e[0] == 'state']
    if states:
        out += ['', '## Time per phase', '', '| phase | s |', '|---|---|']
        dur = Counter()
        end_t = last.get('t', states[-1][0]) if last else states[-1][0]
        for (t, s), nxt in zip(states, states[1:] + [(end_t, None)]):
            dur[s] += max(0.0, nxt[0] - t)
        for s, d in dur.most_common():
            out.append(f'| {s} | {d:.0f} |')
        cyc = [e for e in events if e[0] == 'cycle' or (e[0] == 'state' and 'CYCLE' in e[2].upper())]
        if cyc:
            out += ['', 'cycle marks: ' + ', '.join(f'{e[1]:.0f} s {e[2]}' for e in cyc)]

    # ---- recoveries
    nav_fail = [e for e in events if e[0] == 'nav' and ('failed' in e[2] or 'timed out' in e[2]
                                                        or 'rejected' in e[2])]
    safety_stop = [e for e in events if 'stopped by safety' in e[2] or 'straight move stopped' in e[2]]
    resend = [e for e in events if 'sent again' in e[2]]
    refused = [e for e in events if e[0] == 'safety' and 'no reverse' in e[2]]
    out += ['', '## Recoveries', f'- Nav2 attempts failed / timed out: **{len(nav_fail)}**',
            f'- moves stopped by the safety monitor: **{len(safety_stop)}**',
            f'- goals re-sent after the tag anchor moved: {len(resend)}',
            f'- reverses refused (edge / obstacle behind): {len(refused)}']
    for e in (nav_fail + safety_stop)[:15]:
        out.append(f'  - {e[1]:.0f} s [{e[0]}] {e[2]}')

    # ---- safety
    sf = [r['data'] for r in by['safety']]
    if sf:
        stuck = [e for e in events if e[0] == 'safety' and e[2].startswith('stuck')]
        tilt = [e for e in events if e[0] == 'safety' and e[2].startswith('tilt')]
        out += ['', '## Safety', f'- stuck events: {len(stuck)}; tilt events: {len(tilt)}; '
                f'max tilt {max(s.get("tilt_deg") or 0 for s in sf):.0f} deg',
                f'- map jumps (RTAB-Map corrections >= 0.3 m / 10 deg): {sf[-1].get("map_jumps")}; '
                f'anchor jumps (tags re-anchored): {sf[-1].get("anchor_jumps")}']
        for e in (stuck + tilt)[:10]:
            out.append(f'  - {e[1]:.0f} s {e[2]}')

    # ---- localisation
    tf = by['tagfix']
    out += ['', '## Localisation']
    if tf:
        errs = [r['err_m'] for r in tf]
        degs = [abs(r['err_deg']) for r in tf]
        ts = [r['t'] for r in tf]
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        out += [f'- tag fixes: {len(tf)}; longest gap between fixes {max(gaps, default=0):.0f} s',
                f'- fused pose vs tags: median {pct(errs, .5):.2f} m, 95 % {pct(errs, .95):.2f} m, '
                f'max {max(errs):.2f} m; heading 95 % {pct(degs, .95):.1f} deg',
                '  (only measured while tags are in view: the start zone)']
    else:
        out.append('- no tag fixes logged')

    # ---- path
    poses = [r['p'] for r in by['pose']]
    dist = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(poses, poses[1:])
               if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.5)
    out += ['', '## Path', f'- estimated distance driven {dist:.1f} m over {len(poses)} pose samples',
            f'- camera frames saved: {len(by["frame"])} (RUN_DIR/frames)']

    p = os.path.join(run_dir, 'power.csv')
    if os.path.exists(p):
        rows = list(csv.DictReader(open(p)))
        if rows:
            out += ['', '## Energy', f'- last power.csv row: {rows[-1]}']

    text = '\n'.join(out) + '\n'
    open(os.path.join(run_dir, 'report.md'), 'w').write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    print(report(ap.parse_args().run_dir))


if __name__ == '__main__':
    main()
