#!/usr/bin/env python3
"""
Simulated motor controller, so scripts/rover_bridge.py can run with no rover or
board. Speaks the protocol of firmware/rover_base/rover_base.ino on a virtual
serial port and keeps its limits: speeds capped at max_speed, "E" every 20 ms,
motors off after 0.5 s with no valid line. The wheels follow the target
instantly and never slip, so this tests the link and the arithmetic, not traction.

    python3 scripts/fake_rover_base.py --link /tmp/fake_rover_base
    (normally started by launch/bridge_test.launch.py)

Motor events go to stdout. Stops by itself on SIGINT or SIGTERM.
"""

import argparse
import math
import os
import pty
import select
import signal
import time
import tty

WATCHDOG_S = 0.5     # rover_base.ino WATCHDOG_MS
REPORT_S = 0.02      # rover_base.ino REPORT_MS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--link', default='/tmp/fake_rover_base', help='path rover_bridge opens as its port')
    ap.add_argument('--wheel-radius', type=float, default=0.16, help='m; match rover_bridge wheel_radius')
    ap.add_argument('--ticks-per-rev', type=float, default=1440.0, help='match rover_bridge ticks_per_rev')
    ap.add_argument('--max-speed', type=float, default=0.40, help='m/s, rover_base.ino MAX_SPEED_MPS')
    ap.add_argument('--no-encoders', action='store_true', help='no "E" lines, as HAVE_ENCODERS 0')
    args = ap.parse_args()

    # Holding the slave open too means the master keeps working when the bridge
    # closes the port and reconnects, the way a real board stays up on USB.
    master, slave = pty.openpty()
    tty.setraw(master)
    tty.setraw(slave)
    if os.path.lexists(args.link):
        os.remove(args.link)
    os.symlink(os.ttyname(slave), args.link)

    running = [True]
    signal.signal(signal.SIGINT, lambda *_: running.__setitem__(0, False))
    signal.signal(signal.SIGTERM, lambda *_: running.__setitem__(0, False))

    ticks_per_m = args.ticks_per_rev / (2 * math.pi * args.wheel_radius)
    target = [0.0, 0.0]
    ticks = [0.0, 0.0]
    buf = b''
    last_cmd = last_report = last_step = time.monotonic()

    def clamp(v):
        return max(-args.max_speed, min(args.max_speed, v))

    print(f'fake board on {args.link} -> {os.ttyname(slave)}', flush=True)
    os.write(master, b'I rover_base ready\r\n')
    try:
        while running[0]:
            if select.select([master], [], [], 0.005)[0]:
                buf += os.read(master, 256)
                *lines, buf = buf.replace(b'\r', b'\n').split(b'\n')
                for line in (raw.decode(errors='ignore') for raw in lines):
                    if line == 'S':
                        target = [0.0, 0.0]
                        last_cmd = time.monotonic()
                        print('S: motors stopped', flush=True)
                    elif line.startswith('V '):
                        try:
                            new = [clamp(float(v)) for v in line.split()[1:3]]
                        except ValueError:
                            continue
                        if len(new) == 2:
                            if (target == [0.0, 0.0]) != (new == [0.0, 0.0]):
                                print(f'V: {new[0]:+.3f} {new[1]:+.3f} m/s', flush=True)
                            target = new
                            last_cmd = time.monotonic()

            now = time.monotonic()
            if now - last_cmd > WATCHDOG_S and target != [0.0, 0.0]:
                target = [0.0, 0.0]
                print('watchdog stop', flush=True)
                os.write(master, b'I watchdog stop\r\n')
            for i in (0, 1):
                ticks[i] += target[i] * ticks_per_m * (now - last_step)
            last_step = now
            if now - last_report >= REPORT_S:
                last_report = now
                if not args.no_encoders:
                    os.write(master, f'E {int(ticks[0])} {int(ticks[1])}\r\n'.encode())
    finally:
        os.remove(args.link)


if __name__ == '__main__':
    main()
