"""safety_monitor.py logic on synthetic scans (no ROS, no Gazebo).

    python3 -m pytest -q tests
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
import safety_monitor as S  # noqa: E402

ROCKS = [(2.0, 1.2, 0.2), (5.5, 3.6, 0.18), (6.8, 1.0, 0.2), (3.7, 4.1, 0.15)]
N = 720


def raycast(x, y, th, arena=(9.0, 5.0)):
    """Level 2D lidar at (x, y, th) in a walled 9 x 5 m arena with round rocks."""
    a = -math.pi + 2 * math.pi * np.arange(N) / N
    out = np.full(N, np.inf)
    for i, ang in enumerate(a):
        dx, dy = math.cos(th + ang), math.sin(th + ang)
        best = np.inf
        for t in ((0 - x) / dx if dx < 0 else (arena[0] - x) / dx if dx > 0 else np.inf,
                  (0 - y) / dy if dy < 0 else (arena[1] - y) / dy if dy > 0 else np.inf):
            best = min(best, t)
        for cx, cy, r in ROCKS:
            fx, fy = x - cx, y - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - r * r
            disc = b * b - c
            if disc >= 0 and -b - math.sqrt(disc) > 0:
                best = min(best, -b - math.sqrt(disc))
        out[i] = best
    return -math.pi, 2 * math.pi / N, out


LEVEL = np.eye(4)
LEVEL[2, 3] = 0.3                            # a level lidar 0.3 m up


def pts(x, y, th, T=LEVEL):
    amin, inc, r = raycast(x, y, th)
    return S.scan_points(r, amin, inc, T)


def test_icp_recovers_motion():
    old, new = pts(3.0, 2.5, 0.2), pts(3.35, 2.6, 0.32)
    f = S.icp2d(new, old, (0.0, 0.0, 0.0))
    want = S.rel_pose((3.0, 2.5, 0.2), (3.35, 2.6, 0.32))
    assert abs(f[0] - want[0]) < 0.03 and abs(f[1] - want[1]) < 0.03 and abs(f[2] - want[2]) < 0.02
    assert f[3] < S.MATCH_RMS


def feed(det, poses_true, poses_wheel, dt=0.25):
    out = None
    for k, (pt, pw) in enumerate(zip(poses_true, poses_wheel)):
        t = k * dt
        det.add_scan(t, pts(*pt))
        det.add_wheel(t, pw)
        out = det.check(t)
    return out


def test_spinning_wheels_are_slip():
    n = 16                                   # 4 s
    true = [(3.0, 2.5, 0.0)] * n             # the rover does not move
    wheel = [(3.0 + 0.2 * k * 0.25, 2.5, 0.0) for k in range(n)]   # wheels say 0.2 m/s
    assert feed(S.SlipDetector(), true, wheel) is True


def test_real_motion_is_not_slip():
    n = 16
    true = [(3.0 + 0.2 * k * 0.25, 2.5, 0.0) for k in range(n)]
    det = S.SlipDetector()
    assert feed(det, true, true) is False
    assert det.last['scan_m'] > 0.3


def test_partial_slip_on_sand_is_not_stuck():
    n = 16                                   # moving at 60 % of the wheel speed: sand, not stuck
    true = [(3.0 + 0.12 * k * 0.25, 2.5, 0.0) for k in range(n)]
    wheel = [(3.0 + 0.2 * k * 0.25, 2.5, 0.0) for k in range(n)]
    assert feed(S.SlipDetector(), true, wheel) is False


def test_ground_points_of_a_tilted_lidar_are_dropped():
    # lidar 0.9 m up, pitched 17 deg down: forward rays hit the ground ~2.9 m ahead
    p = math.radians(17)
    T = np.eye(4)
    T[:3, :3] = [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
    T[2, 3] = 0.9
    a = np.linspace(-0.5, 0.5, 50)
    r = 0.9 / (math.sin(p) * np.cos(a))      # every ray on the ground
    assert len(S.scan_points(r, a[0], a[1] - a[0], T)) == 0


def test_stall():
    st = S.StallDetector()
    for k in range(40):                      # 4 s of 0.15 m/s commanded, wheels still
        st.add_cmd(k * 0.1, 0.15)
        st.add_wheel(k * 0.1, (1.0, 1.0, 0.0))
    assert st.check(3.9)
    st = S.StallDetector()
    for k in range(40):
        st.add_cmd(k * 0.1, 0.15)
        st.add_wheel(k * 0.1, (1.0 + 0.015 * k, 1.0, 0.0))
    assert not st.check(3.9)


def test_no_stall_when_motion_just_started():
    # standing still 7 s with no commands, then 0.5 s of a back-off command
    st = S.StallDetector()
    for k in range(70):
        st.add_wheel(k * 0.1, (1.0, 1.0, 0.0))
    for k in range(25):
        st.add_cmd(7.0 + k * 0.02, -0.15)
        st.add_wheel(7.0 + k * 0.02, (1.0, 1.0, 0.0))
    assert not st.check(7.5)


def test_no_stall_across_a_command_gap():
    st = S.StallDetector()
    for k in range(10):
        st.add_cmd(k * 0.1, 0.15)            # 1 s of command, a 1.5 s gap, 1 s more
    for k in range(10):
        st.add_cmd(2.5 + k * 0.1, 0.15)
    for k in range(36):
        st.add_wheel(k * 0.1, (1.0, 1.0, 0.0))
    assert not st.check(3.5)


def test_tilt_and_jumps():
    assert S.tilt_of((0, 0, 9.81))[0] < 0.1
    g = 9.81
    tilt, roll, pitch = S.tilt_of((-g * math.sin(math.radians(25)), 0, g * math.cos(math.radians(25))))
    assert abs(tilt - 25) < 0.1 and abs(pitch - 25) < 0.1
    assert S.jumped((0, 0, 0), (0.1, 0, 0.05)) is None
    assert S.jumped((0, 0, 0), (0.5, 0, 0))
    assert S.jumped((0, 0, 0), (0, 0, math.radians(12)))


def test_tilt_from_orientation_and_hold():
    # rover pitched 25 deg nose down; IMU mounted rotated 90 deg about z in base_link
    p = math.radians(25)
    q_wb = (0.0, math.sin(p / 2), 0.0, math.cos(p / 2))             # about y
    R_bi = S.quat_matrix(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    R_wi = S.quat_matrix(*q_wb) @ R_bi
    w = math.sqrt(max(0.0, 1 + R_wi[0, 0] + R_wi[1, 1] + R_wi[2, 2])) / 2
    q_wi = ((R_wi[2, 1] - R_wi[1, 2]) / (4 * w), (R_wi[0, 2] - R_wi[2, 0]) / (4 * w),
            (R_wi[1, 0] - R_wi[0, 1]) / (4 * w), w)
    tilt, roll, pitch = S.tilt_of(S.up_in_base(q_wi, R_bi))
    assert abs(tilt - 25) < 0.2 and abs(abs(pitch) - 25) < 0.2 and abs(roll) < 0.2
    lv = S.TiltLevel()
    assert [lv.update(t) for t in (25, 3, 25, 25)] == ['ok', 'ok', 'ok', 'ok']    # spikes do not count
    assert lv.update(25) == 'stop'                                               # held 3 checks
    assert S.TiltLevel().update(40) == 'stop'                                    # past TILT_NOW: at once


def test_feature_motion_recovers_rover_motion():
    rng = np.random.default_rng(1)
    world = rng.uniform([-1, -2], [4, 2], (200, 2))            # features in the OLD frame
    desc = rng.integers(0, 256, (200, 32), dtype=np.uint8)
    dx, dy, dth = 0.30, 0.05, math.radians(8)                  # rover motion, old frame
    R, t = S._se2(dx, dy, dth)
    new = (world - t) @ R                                       # the same points seen after it
    keep = rng.permutation(200)[:150]
    f = S.feature_motion((new[keep], desc[keep]), (world, desc))
    assert f and abs(f[0] - dx) < 0.01 and abs(f[1] - dy) < 0.01 and abs(f[2] - dth) < 0.01
    # spinning wheels, camera still: SlipDetector says slip
    sd = S.SlipDetector(S.feature_motion)
    for k in range(25):
        tk = k * 0.25
        sd.add_wheel(tk, (0.2 * tk, 0.0, 0.0))
        sd.add_scan(tk, (world, desc))
        sd.check(tk)
    assert sd.slipping and sd.last['scan_m'] < 0.01


def test_off_walls_drops_points_near_walls():
    # rover at arena (8.0, 2.5) facing east: base x = arena x
    T = np.eye(4)
    T[:2, 3] = (8.0, 2.5)
    pts = np.array([[0.5, 0.0], [0.75, 0.0], [1.0, 0.0], [0.0, 2.4], [0.0, 1.0]])
    kept = S.off_walls(pts, T, 9.0, 5.0, 0.30)
    assert kept.tolist() == [[0.5, 0.0], [0.0, 1.0]]


def test_pick_source_prefers_camera_then_lidar():
    cam, scan = S.SlipDetector(), S.SlipDetector()
    det = {'camera': cam, 'scan': scan}
    assert S.pick_source(det, 10.0) is None
    scan.judged_t = 9.5
    assert S.pick_source(det, 10.0) == 'scan'           # camera never judged: the lidar
    cam.judged_t = 9.0
    assert S.pick_source(det, 10.0) == 'camera'         # camera judged: the camera
    assert S.pick_source(det, 12.2) == 'scan'           # camera stale, lidar still fresh
    assert S.pick_source({'camera': cam}, 20.0) is None
