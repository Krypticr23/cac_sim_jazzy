#!/usr/bin/env python3
"""
Bridge between ROS 2 and the REAL rover's motor controller (basic functions).

    ros2 run cac_sim rover_bridge.py --ros-args -p port:=/dev/rover_mcu
    (normally started by launch/rover_real.launch.py)

ROS side
  subscribes  /cmd_vel   geometry_msgs/Twist   linear.x (m/s), angular.z (rad/s)
              /estop     std_msgs/Bool         true = stop and ignore /cmd_vel until false
  publishes   /odom      nav_msgs/Odometry     wheel odometry, frame odom -> base_footprint
              TF odom -> base_footprint        (publish_tf:=false if an EKF publishes it)
              /rover/status  std_msgs/String   link state, once a second

Serial side, ASCII lines at `baud`; two protocols (parameter `protocol`):
 protocol:=cac (default; firmware/rover_base/rover_base.ino)
  host -> MCU   "V <left m/s> <right m/s>\\n"   at `rate` Hz, even when stopped
                "S\\n"                          stop now
  MCU  -> host  "E <left ticks> <right ticks>\\n"  cumulative encoder counts
                "I <text>"                     info, logged
 protocol:=drive (the team's ESP32 sketch: HELLO / DRIVE / STOP / PING, open loop)
  host -> MCU   "HELLO,1"  once after the port opens   -> "HELLO_ACK,1,ESP32_ROVER,1"
                "DRIVE,<seq>,<left pwm>,<right pwm>"   at `rate` Hz, pwm -255..255
                "STOP,<seq>"                           stop now
  MCU  -> host  "ACK,..." / "ERR,..." (logged), "RC,<ch5>,<left>,<right>" at 20 Hz:
                ch5 > 1500 = the RC transmitter has taken over (manual) and DRIVE is
                ignored by the MCU. No speed loop: m/s -> pwm is linear with
                `max_wheel_speed` (m/s at pwm 255) and capped at `pwm_limit`.
                "ENC,<ts_ms>,<fl>,<fr>,<rl>,<rr>" at 50 Hz from the v2 board
                (motor_esp32_v2): cumulative x4 counts per wheel. Left = mean of FL and
                RL, right = mean of FR and RR, then the same swap_sides / invert_*
                as the pwm, so set the sketch's ENC_INV so that a POSITIVE pwm on a
                wheel counts UP. The v1 sketch sends no ENC: odometry is then
                dead-reckoned from the commands, as it is whenever ENC stops for
                `enc_timeout` s (a dead encoder board must not freeze /odom).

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
import signal
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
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
        self.port = p('port', '/dev/rover_mcu').value
        self.baud = p('baud', 115200).value
        self.rate = p('rate', 20.0).value
        self.wheel_r = p('wheel_radius', 0.16).value          # m, rover.urdf.xacro
        self.track = p('track', 0.74).value                   # m, wheel centre to wheel centre
        self.track_scale = p('track_scale', 1.0).value        # effective skid-steer track / track
        self.ticks_rev = p('ticks_per_rev', 1440.0).value     # encoder ticks per WHEEL revolution
        self.encoders = p('encoders', True).value
        # broken encoders to leave out of their side's mean, e.g. 'FL' or 'FL,RR'
        names = ('FL', 'FR', 'RL', 'RR')
        skip = {s.strip().upper() for s in p('ignore_encoders', '').value.split(',') if s.strip()}
        if skip - set(names) or skip >= {'FL', 'RL'} or skip >= {'FR', 'RR'}:
            raise ValueError(f'ignore_encoders={sorted(skip)}: use FL FR RL RR, keeping one per side')
        self.enc_left = [i for i in (0, 2) if names[i] not in skip]     # into ENC's FL, FR, RL, RR
        self.enc_right = [i for i in (1, 3) if names[i] not in skip]
        self.max_v = p('max_linear', 0.30).value              # m/s
        self.max_w = p('max_angular', 0.8).value              # rad/s
        self.max_acc = p('max_accel', 0.5).value              # m/s^2 per wheel
        self.cmd_timeout = p('cmd_timeout', 0.5).value        # s
        self.publish_tf = p('publish_tf', True).value
        self.odom_frame = p('odom_frame', 'odom').value
        self.base_frame = p('base_frame', 'base_footprint').value
        self.protocol = p('protocol', 'cac').value             # 'cac' or 'drive'
        # drive protocol only: wheel speed at pwm 255 (50 rpm motors, user 2026-12-14; 0.160 m
        # wheel -> 0.42 m/s no-load; MEASURE it) and a pwm cap for bench testing
        self.max_ws = p('max_wheel_speed', 50 / 60 * math.pi * 0.160).value
        self.pwm_limit = int(p('pwm_limit', 80).value)
        if self.protocol not in ('cac', 'drive'):
            raise ValueError(f"protocol must be 'cac' or 'drive', not {self.protocol!r}")
        # wiring fixes on the host side (the MCU code stays as it is):
        # swap_sides = the MCU's "left" output drives the right wheels;
        # invert_left/right = that side turns backwards when told forwards
        self.swap_sides = p('swap_sides', False).value
        self.invert_left = p('invert_left', False).value
        self.invert_right = p('invert_right', False).value
        self.seq = 0
        self.manual = False            # drive protocol: RC override active (MCU says so)
        self.rc_pwm = (0, 0)
        self.hello = False
        # drive protocol: ENC lines are used while they arrive (v2 board), dead reckoning otherwise
        self.enc_timeout = p('enc_timeout', 0.5).value         # s
        self.enc_seen = None           # monotonic time of the last ENC line
        self.enc_ts = None             # its board time (ms): going backwards = the board rebooted
        self.enc_counts = None         # FL, FR, RL, RR as received
        self.enc_bad = 0               # ENC lines that did not parse
        self.enc_lost = False          # ENC went quiet after it had started (logged once)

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
        self.get_logger().info(f'rover_bridge on {self.port} @ {self.baud}, protocol={self.protocol}, '
                               f'encoders={self.encoders}'
                               + (f', pwm_limit={self.pwm_limit}, max_wheel_speed={self.max_ws:.3f} m/s'
                                  if self.protocol == 'drive' else ''))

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
            self.send_stop()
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
            if self.protocol == 'drive':
                self.hello = False
                self.ser.write(b'HELLO,1\n')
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
                self.last_ticks = self.enc_ts = None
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
            elif self.protocol == 'drive':
                self.on_drive_line(line)

    def enc_live(self):
        """Are wheel ticks driving /odom right now?"""
        if self.protocol == 'cac':
            return self.encoders
        return (self.encoders and self.enc_seen is not None
                and time.monotonic() - self.enc_seen < self.enc_timeout)

    def on_enc(self, f):
        try:
            ts, fl, fr, rl, rr = (int(v) for v in f[1:6])
        except ValueError:
            self.enc_bad += 1
            return
        now = time.monotonic()
        if self.enc_ts is not None and ts < self.enc_ts:
            self.get_logger().warn('ENC: board time went backwards (MCU rebooted): counts restart')
            self.last_ticks = None
        elif self.enc_seen is not None and now - self.enc_seen >= self.enc_timeout:
            # the gap was dead-reckoned already; its ticks must not be counted twice
            self.last_ticks = None
        if self.enc_seen is None:
            self.get_logger().info('ENC lines arriving: wheel odometry from the encoders'
                                   + ('' if self.encoders else ' NOT used (encoders:=false)'))
        self.enc_seen, self.enc_ts, self.enc_counts = now, ts, (fl, fr, rl, rr)
        if self.encoders:
            c = (fl, fr, rl, rr)
            left = sum(c[i] for i in self.enc_left) / len(self.enc_left)
            right = sum(c[i] for i in self.enc_right) / len(self.enc_right)
            self.on_ticks(*self.hw_unmap(left, right), t=ts / 1000.0)

    def on_drive_line(self, line):
        f = line.split(',')
        if f[0] == 'ENC' and len(f) == 6:
            self.on_enc(f)
        elif f[0] == 'RC' and len(f) == 4:
            try:
                ch5, left, right = int(f[1]), int(f[2]), int(f[3])
            except ValueError:
                return
            manual = ch5 > 1500
            if manual != self.manual:
                self.get_logger().warn('RC OVERRIDE: transmitter is driving, /cmd_vel ignored'
                                       if manual else 'RC override off: back to /cmd_vel')
            self.manual, self.rc_pwm = manual, (left, right)
        elif f[0] == 'HELLO_ACK':
            self.hello = True
            self.get_logger().info(f'MCU: {line}')
        elif f[0] == 'ERR':
            self.get_logger().error(f'MCU: {line}', throttle_duration_sec=2.0)
        elif f[0] not in ('ACK', 'PONG') and line:
            self.get_logger().info(f'MCU: {line}', throttle_duration_sec=5.0)

    # ----------------------------------------------------- protocol output
    def hw_map(self, left, right):
        """Rover-frame wheel values <-> MCU channel values (its own inverse)."""
        if self.invert_left:
            left = -left
        if self.invert_right:
            right = -right
        return (right, left) if self.swap_sides else (left, right)

    def hw_unmap(self, a, b):
        if self.swap_sides:
            a, b = b, a
        return (-a if self.invert_left else a), (-b if self.invert_right else b)

    def to_pwm(self, left, right):
        """m/s -> pwm, scaled together so a capped turn keeps its shape."""
        k = 255.0 / self.max_ws
        pl, pr = left * k, right * k
        m = max(abs(pl), abs(pr))
        if m > self.pwm_limit:
            pl, pr = pl * self.pwm_limit / m, pr * self.pwm_limit / m
        return int(round(pl)), int(round(pr))

    def send_speeds(self, left, right):
        """Send wheel speeds; return the speeds the wheels should actually get."""
        if self.protocol == 'cac':
            a, b = self.hw_map(left, right)
            self.write(f'V {a:.3f} {b:.3f}')
            return left, right
        pl, pr = self.to_pwm(left, right)
        a, b = self.hw_map(pl, pr)
        self.seq += 1
        self.write(f'DRIVE,{self.seq},{a},{b}')
        return pl * self.max_ws / 255, pr * self.max_ws / 255

    def send_stop(self):
        if self.protocol == 'cac':
            self.write('S')
        else:
            self.seq += 1
            self.write(f'STOP,{self.seq}')

    # ------------------------------------------------------------- odometry
    def on_ticks(self, left, right, t=None):
        """Cumulative left/right ticks; t = the board's timestamp in s if it sends one."""
        now = time.monotonic() if t is None else t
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
        if self.estop or self.manual:
            self.out = [0.0, 0.0]      # manual: restart the ramp from 0 when RC lets go
        applied = self.send_speeds(*self.out)
        if self.manual:                # the MCU drives from RC; dead-reckon what it applies
            applied = tuple(v * self.max_ws / 255 for v in self.hw_unmap(*self.rc_pwm))
        live = self.enc_live()
        if self.protocol == 'drive' and self.encoders and self.enc_seen is not None and live == self.enc_lost:
            self.enc_lost = not live
            if self.enc_lost:
                self.get_logger().error(f'ENC lines stopped (> {self.enc_timeout} s): odometry now '
                                        'dead-reckoned from the commands')
            else:
                self.get_logger().info('ENC lines back: odometry from the encoders again')
        if not live:               # dead reckoning from what was commanded
            self.integrate(applied[0] * dt, applied[1] * dt, dt)
        self.publish_odom()

    def status(self):
        link = 'connected' if self.ser is not None else 'DISCONNECTED'
        if self.protocol == 'drive' and self.ser is not None and not self.hello:
            link += ' (no HELLO_ACK yet: wrong firmware/port?)'
        if self.protocol == 'drive':
            if self.enc_counts is None:
                link += ', no ENC (dead reckoning)'
            else:
                link += (f', ENC {"live" if self.enc_live() else "STALE (dead reckoning)"} '
                         f'FL {self.enc_counts[0]} FR {self.enc_counts[1]} '
                         f'RL {self.enc_counts[2]} RR {self.enc_counts[3]}')
        cmd = 'RC MANUAL' if self.manual else 'estop' if self.estop else ('idle' if time.monotonic() - self.last_cmd > self.cmd_timeout else 'driving')
        self.status_pub.publish(String(data=f'serial {link}, {cmd}, wheels {self.out[0]:+.2f} {self.out[1]:+.2f} m/s, '
                                            f'odom ({self.x:.2f}, {self.y:.2f}, {math.degrees(self.th):.0f} deg)'))

    def shutdown(self):
        for _ in range(3):
            self.send_stop()
            time.sleep(0.05)


def main():
    rclpy.init()
    node = RoverBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl+C reaches us twice (terminal + ros2 launch forwarding it): don't let
        # the second one cut the stop commands short
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
