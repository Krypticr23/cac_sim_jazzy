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
                RL, right = mean of FR and RR (one wheel alone if the other's encoder
                is bad: ignore_encoders:=FL, or found by enc_auto_drop, see EncoderPairs),
                then the same swap_sides / invert_*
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


WHEELS = ('fl', 'fr', 'rl', 'rr')      # the order of the ENC line
PAIRS = ((0, 2), (1, 3))               # MCU left channel FL+RL, right channel FR+RR


class EncoderPairs:
    """Four wheel counters -> one count per side, with a bad encoder left out.

    Each side has two wheels on one motor channel, so they should count alike.
    A wheel is dropped (for the rest of the run) when
      * it is named in `ignore`, or
      * auto: over `strikes` checks in a row it moved less than `ratio` of its
        partner, or the other way from what the side was commanded. A check is
        made every time the faster wheel of the pair has moved `check_ticks`.
    A single frame in which one wheel jumps more than `spike_ticks` while its
    partner does not is replaced by the partner's count for that frame.
    Never both wheels of a side: with no partner left to compare there is no
    way to tell which one is lying, so the second is kept.
    Pure Python (no ROS), so tests/test_rover_bridge.py can run it.
    """

    def __init__(self, ignore=(), auto=True, check_ticks=200, ratio=0.5, strikes=3, spike_ticks=400):
        self.dropped = {}                      # wheel index -> reason
        for name in ignore:
            i = WHEELS.index(name)
            if any(j in self.dropped for j in self.partner_pair(i)):
                raise ValueError(f'ignore_encoders drops both wheels of one side: {sorted(ignore)}')
            self.dropped[i] = 'ignore_encoders'
        self.auto, self.check_ticks, self.ratio = auto, check_ticks, ratio
        self.need, self.spike = strikes, spike_ticks
        self.last = None                       # the previous four counts
        self.side = [0.0, 0.0]                 # cumulative counts per side
        self.win = [0.0] * 4                   # per-wheel counts since the side's last check
        self.strike = [0] * 4
        self.spikes = [0] * 4
        self.events = []                       # messages for the node to log, drained by it

    @staticmethod
    def partner_pair(i):
        return next(p for p in PAIRS if i in p)

    def reset(self):
        """Counts restart (board reboot, serial gap): the next frame is a new baseline."""
        self.last = None

    def update(self, counts, cmd=(0.0, 0.0)):
        """counts = FL, FR, RL, RR; cmd = the commanded pwm per MCU channel (left, right),
        only its sign is used. Returns cumulative (left, right) side counts."""
        if self.last is None:
            self.last = tuple(counts)
            self.win = [0.0] * 4
            return tuple(self.side)
        d = [c - l for c, l in zip(counts, self.last)]
        self.last = tuple(counts)
        for s, (a, b) in enumerate(PAIRS):
            for i, j in ((a, b), (b, a)):      # spike: one wheel jumps, its partner does not
                if abs(d[i]) > self.spike and abs(d[j]) <= self.spike and j not in self.dropped:
                    self.spikes[i] += 1
                    self.events.append(f'ENC {WHEELS[i].upper()} jumped {d[i]} counts in one frame '
                                       f'({WHEELS[j].upper()} {d[j]}): frame ignored for it')
                    d[i] = d[j]
            good = [i for i in (a, b) if i not in self.dropped]
            self.side[s] += sum(d[i] for i in good) / len(good)
            if self.auto and len(good) == 2:
                self.check(a, b, d, cmd[s])
        return tuple(self.side)

    def check(self, a, b, d, cmd):
        self.win[a] += d[a]
        self.win[b] += d[b]
        wa, wb = self.win[a], self.win[b]
        if max(abs(wa), abs(wb)) < self.check_ticks:
            return
        self.win[a] = self.win[b] = 0.0
        same_way = wa * wb > 0
        if same_way and min(abs(wa), abs(wb)) >= self.ratio * max(abs(wa), abs(wb)):
            self.strike[a] = self.strike[b] = 0
            return
        # which one is wrong: the one going against the command, else the one that counted less
        sus = None
        if not same_way and cmd:
            sus = a if wa * cmd < 0 else b if wb * cmd < 0 else None
        if sus is None:
            sus = a if abs(wa) < abs(wb) else b
        other = b if sus == a else a
        self.strike[other] = 0
        self.strike[sus] += 1
        if self.strike[sus] >= self.need:
            self.dropped[sus] = (f'auto: {self.need} checks in a row against {WHEELS[other].upper()} '
                                 f'(last {wa if sus == a else wb:+.0f} vs {wb if sus == a else wa:+.0f})')
            self.events.append(f'ENC {WHEELS[sus].upper()} DROPPED, its side now counts from '
                               f'{WHEELS[other].upper()} alone: {self.dropped[sus]}')

    def describe(self):
        if not self.dropped:
            return ''
        return ', using ' + ' '.join(w.upper() for i, w in enumerate(WHEELS) if i not in self.dropped) \
            + ' (' + '; '.join(f'{WHEELS[i].upper()} out: {r}' for i, r in sorted(self.dropped.items())) + ')'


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
        # a bad wheel encoder: name it (ignore_encoders:=FL, or 'FL,RR', one per side at most) or
        # let the bridge find it (enc_auto_drop); its side then counts from the other wheel alone
        ignore = [w.strip().lower() for w in str(p('ignore_encoders', '').value).split(',') if w.strip()]
        bad = [w for w in ignore if w not in WHEELS]
        if bad:
            raise ValueError(f'ignore_encoders: {bad} are not wheels; use FL FR RL RR (as the ENC line names them)')
        m_tick = 2 * math.pi * self.wheel_r / self.ticks_rev
        self.pairs = EncoderPairs(ignore, auto=p('enc_auto_drop', True).value,
                                  check_ticks=0.25 / m_tick,                 # a check every 0.25 m
                                  # 3x the top wheel speed over one 50 Hz frame, plus slack
                                  spike_ticks=3 * self.max_ws * 0.02 / m_tick + 50)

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
            if self.last_ticks is None:        # any restart above, or a serial drop
                self.pairs.reset()
            # the commanded direction per MCU channel (the RC's when it drives)
            cmd = self.rc_pwm if self.manual else self.hw_map(*self.out)
            left, right = self.pairs.update((fl, fr, rl, rr), cmd=cmd)
            for e in self.pairs.events:
                if 'DROPPED' in e:
                    self.get_logger().error(e)
                else:
                    self.get_logger().warn(e, throttle_duration_sec=2.0)
            self.pairs.events.clear()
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
                         f'RL {self.enc_counts[2]} RR {self.enc_counts[3]}'
                         + self.pairs.describe())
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
