#!/usr/bin/env python3
"""
Run the full-autonomy mission over a set of arena variations and tabulate the
referee's results (evaluate_run.py).

    python3 scripts/run_autonomy_suite.py --presets schematic random slalom --seeds 1 2 3
    python3 scripts/run_autonomy_suite.py --report /tmp/cac_suite        # table only

Each run is `ros2 launch cac_sim autonomy.launch.py gui:=false evaluate:=true`
in its own process group, ROS domain and Gazebo partition, so it cannot see or
be killed together with anything else on the machine. A run ends when the
referee writes result.json or after --wall-timeout; the whole group is then
stopped (INT, TERM, KILL). Results: <out>/<preset>_<seed>/result.json and
<out>/summary.json.
"""

import argparse
import json
import os
import signal
import subprocess
import time


def run(preset, seed, out, domain, wall_timeout, extra):
    d = os.path.join(out, f'{preset}_{seed}')
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), GZ_PARTITION=f'cacsuite_{domain}',
               ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', GZ_IP='127.0.0.1')
    cmd = ['ros2', 'launch', 'cac_sim', 'autonomy.launch.py', f'variant:={preset}', f'seed:={seed}',
           f'run_dir:={d}', 'gui:=false', 'evaluate:=true', *extra]
    with open(os.path.join(d, 'launch.log'), 'w') as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        res = os.path.join(d, 'result.json')
        while not os.path.exists(res) and p.poll() is None and time.time() - t0 < wall_timeout:
            time.sleep(5)
        time.sleep(2)
        for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 1)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(wait)
    if os.path.exists(res):
        r = json.load(open(res))
    else:
        r = {'preset': preset, 'seed': seed, 'final_state': 'NO_RESULT'}
    r['wall_s'] = round(time.time() - t0)
    return r


COLS = [('run', 16), ('final_state', 8), ('cycles', 6), ('berm_cubes', 5), ('wall_events', 4),
        ('boulder_events', 4), ('crater_events', 4), ('loc_err_mean', 6), ('loc_err_max', 6),
        ('points_rough', 6), ('mission_time_s', 7)]


def table(results):
    hdr = ['run', 'state', 'cyc', 'berm', 'wall', 'bldr', 'crtr', 'loc m', 'locmax', 'pts', 't s']
    lines = ['  '.join(h.ljust(w) for h, (_, w) in zip(hdr, COLS))]
    for r in results:
        row = dict(r, run=f'{r["preset"]}_{r["seed"]}')
        lines.append('  '.join(str(row.get(k, '-') if row.get(k) is not None else '-')[:w].ljust(w)
                               for k, w in COLS))
    ok = [r for r in results if r.get('cycles')]
    lines.append(f'{len(ok)}/{len(results)} runs completed at least one cycle; '
                 f'{sum(1 for r in results if (r.get("cycles") or 0) >= 2)} two or more; '
                 f'{sum(1 for r in results if r.get("wall_events") or r.get("boulder_events") or r.get("crater_events"))}'
                 f' with a rule event')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--presets', nargs='+', default=['schematic', 'random', 'slalom', 'crater_route'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2])
    ap.add_argument('--out', default='/tmp/cac_suite')
    ap.add_argument('--domain', type=int, default=48)
    ap.add_argument('--wall-timeout', type=float, default=1800)
    ap.add_argument('--report', metavar='DIR', help='print the table for an existing suite dir and exit')
    ap.add_argument('extra', nargs='*', help='more launch args, e.g. cycles:=1')
    a = ap.parse_args()
    if a.report:
        rs = []
        for name in sorted(os.listdir(a.report)):
            f = os.path.join(a.report, name, 'result.json')
            if os.path.exists(f):
                rs.append(json.load(open(f)))
        print(table(rs))
        return
    os.makedirs(a.out, exist_ok=True)
    results = []
    for preset in a.presets:
        for seed in a.seeds:
            print(f'=== {preset} {seed} ({time.strftime("%H:%M:%S")})', flush=True)
            r = run(preset, seed, a.out, a.domain, a.wall_timeout, a.extra)
            results.append(r)
            print(table([r]).splitlines()[1], flush=True)
            json.dump(results, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(table(results))


if __name__ == '__main__':
    main()
