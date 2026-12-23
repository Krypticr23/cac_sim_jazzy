#!/usr/bin/env python3
"""
Simulated motor controller, so scripts/rover_bridge.py can run with no rover or
board. Speaks the protocol of firmware/rover_base/rover_base.ino on a virtual
serial port and keeps its limits: speeds capped at max_speed, "E" every 20 ms,
motors off after 0.5 s with no valid line. The wheels follow the target
instantly and never slip, so this tests the link and the arithmetic, not traction.

    python3 scripts/fake_rover_base.py --link /tmp/fake_rover_base
    (normally started by launch/bridge_test.launch.py)

--protocol drive plays the TEAM's ESP32 sketch instead (rover_bridge.py
mcu_protocol:=drive): "HELLO,1" -> "HELLO_ACK,1,ESP32_ROVER,1", "DRIVE,seq,l,r"
(raw pwm -255..255) -> "ACK,seq", "STOP,seq", "PING" -> "PONG"; "RC,<ch5>,<l>,<r>"
every 50 ms (ch5 1000 = auto; --rc-manual sends 2000, the transmitter override);
motors off after 300 ms with no command (HOST_TIMEOUT). No encoders, as the v1 sketch;
--enc plays the v2 board (motor_esp32_v2): "ENC,<ts_ms>,<fl>,<fr>,<rl>,<rr>" every 20 ms,
x4 counts from wheel speed = pwm / 255 * max_speed (--enc-stop: the encoders go quiet
after that many s, to test the bridge's fallback).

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
DRIVE_TIMEOUT_S = 0.3    # team sketch HOST_TIMEOUT
RC_PERIOD_S = 0.05       # team sketch: RC telemetry at 20 Hz


def drive_board(args, master, running):
    """The team ESP32 sketch's side of the link (see the docstring)."""
    pwm = [0, 0]
    buf = b''
    last_cmd = last_rc = last_enc = t0 = time.monotonic()
    ticks_per_m = args.ticks_per_rev / (2 * math.pi * args.wheel_radius)
    enc = [0.0, 0.0, 0.0, 0.0]          # FL, FR, RL, RR
    weak = {("fl", "fr", "rl", "rr").index(k): float(v)
            for k, v in (w.split("=") for w in args.enc_weak.split(",") if w)}
    ch5 = 2000 if args.rc_manual else 1000
    while running[0]:
        if select.select([master], [], [], 0.005)[0]:
            buf += os.read(master, 256)
            *lines, buf = buf.replace(b'\r', b'\n').split(b'\n')
            for line in (raw.decode(errors='ignore').strip() for raw in lines):
                f = line.split(',')
                if f[0] == 'HELLO':
                    os.write(master, b'HELLO_ACK,1,ESP32_ROVER,1\r\n')
                    print('HELLO: acked', flush=True)
                elif f[0] == 'PING':
                    os.write(master, b'PONG\r\n')
                elif f[0] == 'STOP' and len(f) == 2:
                    pwm = [0, 0]
                    last_cmd = time.monotonic()
                    os.write(master, f'ACK,{f[1]}\r\n'.encode())
                    print('STOP: motors stopped', flush=True)
                elif f[0] == 'DRIVE' and len(f) == 4:
                    try:
                        new = [max(-255, min(255, int(v))) for v in f[2:4]]
                    except ValueError:
                        os.write(master, f'ERR,{f[1]},BAD_ARGS\r\n'.encode())
                        continue
                    last_cmd = time.monotonic()
                    os.write(master, f'ACK,{f[1]}\r\n'.encode())
                    if ch5 > 1500:
                        continue            # the transmitter has the motors
                    if (pwm == [0, 0]) != (new == [0, 0]):
                        print(f'DRIVE: {new[0]:+d} {new[1]:+d} pwm', flush=True)
                    pwm = new
                elif line:
                    os.write(master, f'ERR,0,UNKNOWN,{f[0]}\r\n'.encode())
        now = time.monotonic()
        if now - last_cmd > DRIVE_TIMEOUT_S and pwm != [0, 0]:
            pwm = [0, 0]
            print('host timeout stop', flush=True)
        if args.enc and now - last_enc >= REPORT_S:
            dt, last_enc = now - last_enc, now
            for i, side in enumerate((0, 1, 0, 1)):
                enc[i] += pwm[side] / 255 * args.max_speed * dt * ticks_per_m * weak.get(i, 1.0)
            if not args.enc_stop or now - t0 < args.enc_stop:
                ms = int((now - t0) * 1000)
                os.write(master, ('ENC,%d,%d,%d,%d,%d\r\n' % (ms, *(round(v) for v in enc))).encode())
        if now - last_rc >= RC_PERIOD_S:
            last_rc = now
            os.write(master, f'RC,{ch5},{pwm[0]},{pwm[1]}\r\n'.encode())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--link', default='/tmp/fake_rover_base', help='path rover_bridge opens as its port')
    ap.add_argument('--wheel-radius', type=float, default=0.16, help='m; match rover_bridge wheel_radius')
    ap.add_argument('--ticks-per-rev', type=float, default=1440.0, help='match rover_bridge ticks_per_rev')
    ap.add_argument('--max-speed', type=float, default=0.40, help='m/s, rover_base.ino MAX_SPEED_MPS')
    ap.add_argument('--no-encoders', action='store_true', help='no "E" lines, as HAVE_ENCODERS 0')
    ap.add_argument('--protocol', choices=('cac', 'drive'), default='cac',
                    help="cac: firmware/rover_base; drive: the team's ESP32 sketch")
    ap.add_argument('--enc', action='store_true', help='drive: send ENC lines, as the v2 board')
    ap.add_argument('--enc-stop', type=float, default=0.0, help='drive --enc: stop ENC after this many s')
    ap.add_argument('--enc-weak', default='',
                    help="drive --enc: a bad encoder, WHEEL=FACTOR, e.g. fl=0.2 counts 20%% of its pulses")
    ap.add_argument('--rc-manual', action='store_true', help='drive: report the RC override as on')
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

    print(f'fake board ({args.protocol}) on {args.link} -> {os.ttyname(slave)}', flush=True)
    if args.protocol == 'drive':
        try:
            drive_board(args, master, running)
        finally:
            os.remove(args.link)
        return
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
