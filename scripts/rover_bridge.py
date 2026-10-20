#!/usr/bin/env python3
"""
Bridge between ROS 2 and the REAL rover's motor controller (basic functions).

    ros2 run cac_sim rover_bridge.py --ros-args -p port:=/dev/ttyACM0
    (normally started by launch/rover_real.launch.py)

ROS side
  subscribes  /cmd_vel   geometry_msgs/Twist   linear.x (m/s), angular.z (rad/s)
              /estop     std_msgs/Bool         true = stop and ignore /cmd_vel until false
  publishes   /odom      nav_msgs/Odometry     wheel odometry, frame odom -> base_footprint
              TF odom -> base_footprint        (publish_tf:=false if an EKF publishes it)
              /rover/status  std_msgs/String   link state, once a second

Serial side, ASCII lines at `baud` (firmware/rover_base/rover_base.ino):
  host -> MCU   "V <left m/s> <right m/s>\\n"   at `rate` Hz, even when stopped
                "S\\n"                          stop now
  MCU  -> host  "E <left ticks> <right ticks>\\n"  cumulative encoder counts
                "I <text>"                     info, logged

SAFETY. The rover stops if /cmd_vel goes quiet for cmd_timeout s, if /estop
is true, or if the serial link drops; the firmware has its own watchdog and
stops if it hears nothing for 0.5 s, so a crashed bridge cannot leave the motors
running. Test with the wheels off the ground first.

ODOMETRY. From encoder ticks when the MCU sends them; otherwise (encoders:=false)
dead-reckoned from the COMMANDED speeds, which is only good for a demo.
Skid steer wheels slip sideways to turn, so wheel odometry over-reports yaw
(the sim measured ~3.6x): `track_scale` multiplies the track used for odometry
and command conversion; calibrate it by commanding a 360 deg turn and scaling
until odometry agrees. The 2D SLAM (slam_toolbox) corrects drift from the scan.
"""

import math
import threading
import time

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool, String
from tf2_ros import TransformBroadcaster

try:
    import serial
except ImportError:            # pragma: no cover
    serial = None


def yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class RoverBridge(Node):
    def __init__(self):
        super().__init__('rover_bridge')
        p = self.declare_parameter
        self.port = p('port', '/dev/ttyACM0').value
        self.baud = p('baud', 115200).value
        self.rate = p('rate', 20.0).value
        self.wheel_r = p('wheel_radius', 0.16).value          # m, rover.urdf.xacro
        self.track = p('track', 0.74).value                   # m, wheel centre to wheel centre
        self.track_scale = p('track_scale', 1.0).value        # effective skid-steer track / track
        self.ticks_rev = p('ticks_per_rev', 1440.0).value     # encoder ticks per WHEEL revolution
        self.encoders = p('encoders', True).value
        self.max_v = p('max_linear', 0.30).value              # m/s
        self.max_w = p('max_angular', 0.8).value              # rad/s
        self.max_acc = p('max_accel', 0.5).value              # m/s^2 per wheel
        self.cmd_timeout = p('cmd_timeout', 0.5).value        # s
        self.publish_tf = p('publish_tf', True).value
        self.odom_frame = p('odom_frame', 'odom').value
        self.base_frame = p('base_frame', 'base_footprint').value

        self.cmd = (0.0, 0.0)          # target wheel speeds, m/s
        self.out = [0.0, 0.0]          # ramped wheel speeds actually sent
        self.last_cmd = 0.0
        self.estop = False
        self.x = self.y = self.th = 0.0
        self.v = self.w = 0.0
        self.last_ticks = None
        self.last_tick_time = None
        self.ser = None
        self.lock = threading.Lock()

        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Bool, '/estop', self.on_estop, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.status_pub = self.create_publisher(String, '/rover/status', 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / self.rate, self.tick)
        self.create_timer(1.0, self.status)
        self.reader = threading.Thread(target=self.read_loop, daemon=True)
        self.reader.start()
        self.get_logger().info(f'rover_bridge on {self.port} @ {self.baud}, encoders={self.encoders}')

    # ------------------------------------------------------------- ROS input
    def on_cmd(self, msg):
        v = max(-self.max_v, min(self.max_v, msg.linear.x))
        w = max(-self.max_w, min(self.max_w, msg.angular.z))
        half = self.track * self.track_scale / 2
        self.cmd = (v - w * half, v + w * half)
        self.last_cmd = time.monotonic()

    def on_estop(self, msg):
        if msg.data and not self.estop:
            self.get_logger().warn('E-STOP')
            self.write('S')
        self.estop = msg.data

    # ---------------------------------------------------------------- serial
    def connect(self):
        if serial is None:
            self.get_logger().error('pyserial missing: sudo apt install python3-serial')
            return False
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.1)
            time.sleep(2.0)            # most Arduinos reset when the port opens
            self.ser.reset_input_buffer()
            self.get_logger().info(f'serial connected: {self.port}')
            return True
        except (serial.SerialException, OSError) as e:
            self.ser = None
            self.get_logger().warn(f'serial {self.port}: {e}; retrying', throttle_duration_sec=5.0)
            return False

    def write(self, line):
        with self.lock:
            if self.ser is None:
                return
            try:
                self.ser.write((line + '\n').encode())
            except (serial.SerialException, OSError) as e:
                self.get_logger().error(f'serial write failed: {e}')
                self.ser = None

    def read_loop(self):
        while rclpy.ok():
            if self.ser is None:
                if not self.connect():
                    time.sleep(1.0)
                    continue
            try:
                raw = self.ser.readline()
            except (serial.SerialException, OSError, TypeError, AttributeError) as e:
                self.get_logger().error(f'serial read failed: {e}')
                with self.lock:
                    self.ser = None
                self.last_ticks = None
                continue
            line = raw.decode(errors='ignore').strip()
            if line.startswith('E ') and self.encoders:
                try:
                    left, right = (int(v) for v in line.split()[1:3])
                except ValueError:
                    continue
                self.on_ticks(left, right)
            elif line.startswith('I '):
                self.get_logger().info(f'MCU: {line[2:]}')

    # ------------------------------------------------------------- odometry
    def on_ticks(self, left, right):
        now = time.monotonic()
        if self.last_ticks is None:
            self.last_ticks, self.last_tick_time = (left, right), now
            return
        m_per_tick = 2 * math.pi * self.wheel_r / self.ticks_rev
        dl = (left - self.last_ticks[0]) * m_per_tick
        dr = (right - self.last_ticks[1]) * m_per_tick
        dt = max(now - self.last_tick_time, 1e-3)
        self.last_ticks, self.last_tick_time = (left, right), now
        self.integrate(dl, dr, dt)

    def integrate(self, dl, dr, dt):
        ds = (dl + dr) / 2
        dth = (dr - dl) / (self.track * self.track_scale)
        self.x += ds * math.cos(self.th + dth / 2)
        self.y += ds * math.sin(self.th + dth / 2)
        self.th = math.atan2(math.sin(self.th + dth), math.cos(self.th + dth))
        self.v, self.w = ds / dt, dth / dt

    def publish_odom(self):
        now = self.get_clock().now().to_msg()
        q = yaw_quat(self.th)
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = now, self.odom_frame, self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        (o.pose.pose.orientation.x, o.pose.pose.orientation.y,
         o.pose.pose.orientation.z, o.pose.pose.orientation.w) = q
        o.twist.twist.linear.x, o.twist.twist.angular.z = self.v, self.w
        # loose, honest covariances: skid steer slips, yaw worst of all
        o.pose.covariance[0] = o.pose.covariance[7] = 0.05
        o.pose.covariance[35] = 0.2
        o.twist.covariance[0], o.twist.covariance[35] = 0.02, 0.1
        # vy: a skid steer does not move sideways (much). Nonzero, because the
        # EKF fuses vy and a zero variance there is an infinitely sure measurement
        o.twist.covariance[7] = 0.005
        for i in (14, 21, 28):
            o.pose.covariance[i] = o.twist.covariance[i] = 1e6
        self.odom_pub.publish(o)
        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, self.odom_frame, self.base_frame
            t.transform.translation.x, t.transform.translation.y = self.x, self.y
            (t.transform.rotation.x, t.transform.rotation.y,
             t.transform.rotation.z, t.transform.rotation.w) = q
            self.tf.sendTransform(t)

    # ------------------------------------------------------------ main loop
    def tick(self):
        dt = 1.0 / self.rate
        stale = time.monotonic() - self.last_cmd > self.cmd_timeout
        target = (0.0, 0.0) if (stale or self.estop) else self.cmd
        step = self.max_acc * dt
        for i in (0, 1):
            d = target[i] - self.out[i]
            self.out[i] += max(-step, min(step, d))
        if self.estop:
            self.out = [0.0, 0.0]
        self.write(f'V {self.out[0]:.3f} {self.out[1]:.3f}')
        if not self.encoders:      # dead reckoning from what was commanded
            self.integrate(self.out[0] * dt, self.out[1] * dt, dt)
        self.publish_odom()

    def status(self):
        link = 'connected' if self.ser is not None else 'DISCONNECTED'
        cmd = 'estop' if self.estop else ('idle' if time.monotonic() - self.last_cmd > self.cmd_timeout else 'driving')
        self.status_pub.publish(String(data=f'serial {link}, {cmd}, wheels {self.out[0]:+.2f} {self.out[1]:+.2f} m/s, '
                                            f'odom ({self.x:.2f}, {self.y:.2f}, {math.degrees(self.th):.0f} deg)'))

    def shutdown(self):
        for _ in range(3):
            self.write('S')
            time.sleep(0.05)


def main():
    rclpy.init()
    node = RoverBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
