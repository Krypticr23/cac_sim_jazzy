#!/usr/bin/env python3
"""
Wheel speed and visual-odometry speed, checked against each other before the EKF
fuses them (rtabmap.launch.py odom_source:=mixed).

  subscribes  /odom              wheel odometry (rover_bridge, or the sim's plugin)
              /odom_visual       rgbd_odometry
  publishes   /speed_check/wheel   the wheel odometry, its speed variance at least
                                   wheel_var (the sim's plugin says 0, i.e. perfect,
                                   and the EKF would then ignore the camera)
              /speed_check/visual  visual odometry with its speed variance at least
                                   visual_var; NOT published while it is lost
                                   (rgbd_odometry: variance >= 1), when its speed is
                                   impossible (|v| > max_speed), or while the wheels
                                   say the rover is stopped or spinning on the spot
                                   (|wheel speed| < still_v): there the camera only adds phantom motion, measured
                                   in the sim at ~1 cm/s, 0.2 m over one run
              /speed_check/status  JSON once a second: both speeds, the camera's share
                                   of the last 10 s, and slip (wheels turning, camera
                                   says the rover is not moving)

Why floors: rgbd_odometry reports ~3e-6 m^2/s^2 (+-2 mm/s) while tracking, which
the EKF would take at its word over the wheels' 0.02 forever, including the moment
it is wrong. visual_var 0.002 (+-4.5 cm/s) still lets the camera lead the wheels
about 10:1, so a 30 % wheel slip shows in the fused speed as ~3 %; and when the
camera loses the ground the wheels carry on alone.
"""

import json
import time
from collections import deque

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


def floor_twist_var(msg, var, idx=(0, 7)):
    """Raise the twist variances at idx to at least var (in place); returns msg."""
    c = list(msg.twist.covariance)
    for i in idx:
        c[i] = max(c[i], var)
    msg.twist.covariance = c
    return msg


def visual_usable(msg, max_speed, lost_var=1.0):
    """rgbd_odometry marks a lost frame with a huge variance (9999)."""
    return msg.twist.covariance[0] < lost_var and abs(msg.twist.twist.linear.x) <= max_speed


def wheels_driving(v, still_v=0.03):
    """Is the rover driving (not stopped, not spinning on the spot), by the wheels?"""
    return v is not None and abs(v) >= still_v


class SpeedCheck(Node):
    def __init__(self):
        super().__init__('speed_check')
        p = self.declare_parameter
        self.wheel_var = p('wheel_var', 0.02).value       # = rover_bridge's vx variance
        self.visual_var = p('visual_var', 0.002).value
        self.max_speed = p('max_speed', 0.6).value         # m/s; nothing on this rover goes faster
        self.still_v = p('still_v', 0.03).value            # m/s: wheels under this = stopped / spinning
        self.slip_wheel = p('slip_wheel', 0.08).value      # m/s the wheels claim ...
        self.slip_visual = p('slip_visual', 0.02).value    # ... while the camera sees under this
        self.pub_w = self.create_publisher(Odometry, '/speed_check/wheel', 10)
        self.pub_v = self.create_publisher(Odometry, '/speed_check/visual', 10)
        self.pub_s = self.create_publisher(String, '/speed_check/status', 10)
        self.create_subscription(Odometry, '/odom', self.on_wheel, 20)
        self.create_subscription(Odometry, '/odom_visual', self.on_visual, 20)
        self.create_timer(1.0, self.status)
        self.wheel_v = self.vis_v = None
        self.vis_t = 0.0
        self.hist = deque()             # (wall time, used?) of visual frames, 10 s
        self.n_lost = self.n_bad = self.n_still = 0

    def on_wheel(self, m):
        self.wheel_v = m.twist.twist.linear.x
        self.pub_w.publish(floor_twist_var(m, self.wheel_var))

    def on_visual(self, m):
        now = time.monotonic()
        ok = visual_usable(m, self.max_speed)
        if not ok:
            if m.twist.covariance[0] >= 1.0:
                self.n_lost += 1
            else:
                self.n_bad += 1
        elif not wheels_driving(self.wheel_v, self.still_v):
            self.n_still += 1           # tracking fine, but not used: see the docstring
            self.vis_v, self.vis_t = m.twist.twist.linear.x, now
        else:
            self.vis_v, self.vis_t = m.twist.twist.linear.x, now
            self.pub_v.publish(floor_twist_var(m, self.visual_var))
        self.hist.append((now, ok))
        while self.hist and now - self.hist[0][0] > 10.0:
            self.hist.popleft()

    def status(self):
        fresh = self.vis_v is not None and time.monotonic() - self.vis_t < 1.0
        share = sum(ok for _, ok in self.hist) / len(self.hist) if self.hist else 0.0
        slip = (fresh and self.wheel_v is not None and abs(self.wheel_v) > self.slip_wheel
                and abs(self.vis_v) < self.slip_visual)
        self.pub_s.publish(String(data=json.dumps({
            'wheel_mps': None if self.wheel_v is None else round(self.wheel_v, 3),
            'visual_mps': round(self.vis_v, 3) if fresh else None,
            'visual_tracking_10s': round(share, 2),
            'visual_lost_frames': self.n_lost,
            'visual_rejected_frames': self.n_bad,
            'visual_skipped_still': self.n_still,
            'slip': slip,
        })))


def main():
    rclpy.init()
    n = SpeedCheck()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
