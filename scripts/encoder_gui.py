#!/usr/bin/env python3
"""Live view of the drive ESP32's encoder counts. Listens only: it never writes to the board.

    python3 scripts/encoder_gui.py [port]        # default /dev/rover_mcu

Close it before launching the rover: rover_bridge.py needs the same port.
"""
import re
import sys
import time
import tkinter as tk

import serial

NAMES = ('Front left', 'Front right', 'Rear left', 'Rear right')
PAT = re.compile(rb'ENC,(\d+),(-?\d+),(-?\d+),(-?\d+),(-?\d+)\n')

port = serial.Serial(sys.argv[1] if len(sys.argv) > 1 else '/dev/rover_mcu', 115200, timeout=0, exclusive=True)
buf, counts, zero, seen = b'', None, [0, 0, 0, 0], 0.0

root = tk.Tk()
root.title('Rover encoders')
root.configure(padx=16, pady=16)
for col, text in enumerate(('Wheel', 'Since zero', 'Direction', 'Raw count')):
    tk.Label(root, text=text, font=('DejaVu Sans', 12, 'bold')).grid(row=0, column=col, padx=14)
cells = []
for row, name in enumerate(NAMES, start=1):
    tk.Label(root, text=name, font=('DejaVu Sans', 18)).grid(row=row, column=0, sticky='w', pady=6)
    delta = tk.Label(root, text='-', font=('DejaVu Sans Mono', 30), width=8)
    way = tk.Label(root, text='-', font=('DejaVu Sans', 18), width=8)
    raw = tk.Label(root, text='-', font=('DejaVu Sans Mono', 14), width=10)
    delta.grid(row=row, column=1)
    way.grid(row=row, column=2)
    raw.grid(row=row, column=3)
    cells.append((delta, way, raw))
status = tk.Label(root, text='waiting for ENC lines...', font=('DejaVu Sans', 12))
status.grid(row=6, column=0, columnspan=4, pady=(12, 4))


def set_zero():
    if counts:
        zero[:] = counts


tk.Button(root, text='Zero', font=('DejaVu Sans', 16), width=12, command=set_zero).grid(row=5, column=0, columnspan=4, pady=(12, 0))


def poll():
    global buf, counts, seen
    try:
        buf += port.read(65536)
    except serial.SerialException as e:
        status.config(text=f'serial error: {e}', fg='red')
        return
    found = list(PAT.finditer(buf))
    if found:
        first = counts is None
        counts = [int(v) for v in found[-1].groups()[1:]]
        buf, seen = buf[found[-1].end():], time.monotonic()
        if first:
            set_zero()
        for (delta, way, raw), c, z in zip(cells, counts, zero):
            d = c - z
            delta.config(text=f'{d:+d}')
            # a few counts of edge jitter is not movement
            way.config(text='UP' if d > 5 else 'DOWN' if d < -5 else 'still',
                       fg='green' if d > 5 else 'blue' if d < -5 else 'gray')
            raw.config(text=str(c))
    buf = buf[-4096:]
    live = time.monotonic() - seen < 0.5
    status.config(text='live' if live else 'NO ENC DATA', fg='green' if live else 'red')
    root.after(50, poll)


poll()
root.mainloop()
