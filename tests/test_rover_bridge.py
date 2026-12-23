"""EncoderPairs (scripts/rover_bridge.py): a bad wheel encoder is left out. No ROS needed."""
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
# rover_bridge imports rclpy & co at the top; only EncoderPairs is tested, so stub them
for name in ('rclpy', 'rclpy.executors', 'rclpy.node', 'geometry_msgs', 'geometry_msgs.msg',
             'nav_msgs', 'nav_msgs.msg', 'std_msgs', 'std_msgs.msg', 'tf2_ros'):
    sys.modules.setdefault(name, types.ModuleType(name))
for mod, attrs in (('rclpy.executors', ['ExternalShutdownException']), ('rclpy.node', ['Node']),
                   ('geometry_msgs.msg', ['TransformStamped', 'Twist']), ('nav_msgs.msg', ['Odometry']),
                   ('std_msgs.msg', ['Bool', 'String']), ('tf2_ros', ['TransformBroadcaster'])):
    for a in attrs:
        if not hasattr(sys.modules[mod], a):
            setattr(sys.modules[mod], a, type(a, (Exception,) if 'Exception' in a else (), {}))
spec = importlib.util.spec_from_file_location('rover_bridge', os.path.join(HERE, '..', 'scripts', 'rover_bridge.py'))
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def drive(ep, frames, step, cmd=(80, 80)):
    """Feed `frames` ENC frames; step = per-frame counts (FL, FR, RL, RR)."""
    c = list(ep.last) if ep.last else [0, 0, 0, 0]
    if ep.last is None:
        ep.update(tuple(c), cmd)
    for _ in range(frames):
        c = [a + b for a, b in zip(c, step)]
        out = ep.update(tuple(c), cmd)
    return out


def test_healthy_wheels_average_and_nothing_dropped():
    ep = rb.EncoderPairs(check_ticks=100)
    left, right = drive(ep, 100, (10, 12, 11, 12))       # some slip between wheels is normal
    assert ep.dropped == {}
    assert left == pytest.approx(100 * 10.5) and right == pytest.approx(100 * 12)


def test_dead_fl_is_dropped_and_left_counts_from_rl():
    ep = rb.EncoderPairs(check_ticks=100)
    drive(ep, 200, (0, 10, 10, 10))                      # FL counts nothing
    assert list(ep.dropped) == [0]
    before = ep.side[0]
    drive(ep, 10, (0, 10, 10, 10))
    assert ep.side[0] - before == pytest.approx(100)     # RL alone, not half of it
    assert any('FL DROPPED' in e for e in ep.events)


def test_weak_fl_dropped_but_one_bad_patch_is_not():
    ep = rb.EncoderPairs(check_ticks=100)
    drive(ep, 10, (3, 10, 10, 10))                       # one check fails...
    drive(ep, 50, (10, 10, 10, 10))                      # ...then it agrees again
    assert ep.dropped == {}
    drive(ep, 60, (3, 10, 10, 10))                       # missing pulses for good
    assert list(ep.dropped) == [0]


def test_backwards_wheel_is_the_one_against_the_command():
    ep = rb.EncoderPairs(check_ticks=100)
    drive(ep, 60, (10, 10, -10, 10), cmd=(80, 80))
    assert list(ep.dropped) == [2]                       # RL, not FL


def test_spike_replaced_by_partner_for_that_frame():
    ep = rb.EncoderPairs(spike_ticks=50)
    drive(ep, 5, (10, 10, 10, 10))
    left, _ = drive(ep, 1, (5000, 10, 10, 10))           # a glitch on FL
    assert left == pytest.approx(60)
    assert ep.spikes[0] == 1 and ep.dropped == {}


def test_reset_rebaselines_after_a_board_reboot():
    ep = rb.EncoderPairs()
    drive(ep, 10, (10, 10, 10, 10))
    ep.reset()
    assert ep.update((0, 0, 0, 0)) == (100, 100)         # counts restarted: no jump backwards


def test_manual_ignore_and_both_wheels_of_a_side_refused():
    ep = rb.EncoderPairs(ignore=['fl'])
    left, _ = drive(ep, 10, (999, 10, 7, 10))
    assert left == pytest.approx(70)
    with pytest.raises(ValueError):
        rb.EncoderPairs(ignore=['fl', 'rl'])


def test_never_drops_both_wheels_of_a_side():
    ep = rb.EncoderPairs(check_ticks=100)
    drive(ep, 100, (0, 10, 10, 10))
    drive(ep, 100, (10, 10, 0, 10))                      # now RL dies too: nothing to compare with
    assert list(ep.dropped) == [0]

