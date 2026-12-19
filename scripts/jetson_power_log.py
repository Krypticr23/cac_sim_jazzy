#!/usr/bin/env python3
"""
Energy log for the Jetson: board input power from `tegrastats`, integrated to Wh.
The rulebook asks for onboard energy to be logged; this is also how to measure
what a settings change costs on the real board.

    python3 jetson_power_log.py --out ~/cac_runs/power_$(date +%F_%H%M).csv
    (rover_real.launch.py power_log:=auto starts it when tegrastats exists)

Writes one CSV row per sample (t s, power W, energy Wh, CPU %, GPU %) and, on
Ctrl-C / SIGTERM, prints and appends a summary: duration, mean and peak W, Wh.
The total input rail is VDD_IN on Orin (POM_5V_IN on older boards); readings
are "<now>mW/<avg>mW", and only <now> is used.
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time

RAIL = re.compile(r'\b(VDD_IN|POM_5V_IN)\s+(\d+)mW')
CPU = re.compile(r'CPU \[([^\]]*)\]')
GPU = re.compile(r'GR3D_FREQ (\d+)%')


def cpu_mean(text):
    loads = [int(m) for m in re.findall(r'(\d+)%@', text)]
    return sum(loads) / len(loads) if loads else ''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.expanduser(f'~/cac_runs/power_{time.strftime("%Y%m%d_%H%M%S")}.csv'))
    ap.add_argument('--interval', type=int, default=1000, help='tegrastats interval, ms')
    a, _ = ap.parse_known_args()      # ignore --ros-args when started by launch
    exe = shutil.which('tegrastats')
    if not exe:
        print('jetson_power_log: no tegrastats (not a Jetson); nothing to log', flush=True)
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    p = subprocess.Popen([exe, '--interval', str(a.interval)], stdout=subprocess.PIPE, text=True)
    stop = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    t0 = last = time.monotonic()
    wh, peak, n, wsum = 0.0, 0.0, 0, 0.0
    unmatched = 0
    with open(a.out, 'w') as f:
        f.write('t_s,power_w,energy_wh,cpu_pct,gpu_pct\n')
        print(f'jetson_power_log: {a.out}', flush=True)
        while not stop[0]:
            line = p.stdout.readline()
            if not line:
                break
            m = RAIL.search(line)
            if not m:
                unmatched += 1
                if unmatched == 5 and n == 0:   # a JetPack whose tegrastats names the rail differently
                    print('jetson_power_log: WARNING no VDD_IN/POM_5V_IN in tegrastats output, '
                          'nothing logged; a line looks like:\n  ' + line.strip(), flush=True)
                continue
            now = time.monotonic()
            w = int(m.group(2)) / 1000.0
            wh += w * (now - last) / 3600.0
            last = now
            n, wsum, peak = n + 1, wsum + w, max(peak, w)
            c = CPU.search(line)
            g = GPU.search(line)
            f.write(f'{now - t0:.1f},{w:.2f},{wh:.4f},{f"{cpu_mean(c.group(1)):.1f}" if c and cpu_mean(c.group(1)) != "" else ""},'
                    f'{g.group(1) if g else ""}\n')
            f.flush()
        p.terminate()
        dur = time.monotonic() - t0
        summary = (f'# {dur:.0f} s, mean {wsum / n if n else 0:.2f} W, peak {peak:.2f} W, '
                   f'{wh:.4f} Wh ({wh * 3600:.0f} J)')
        f.write(summary + '\n')
    print('jetson_power_log: ' + summary[2:], flush=True)


if __name__ == '__main__':
    sys.exit(main())
