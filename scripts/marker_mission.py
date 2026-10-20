#!/usr/bin/env python3
"""
Drive the rover A -> B -> C by servoing on ArUco markers.

For each marker ID in `route_ids`, in order:

    SEARCH    turn in place until the tag is in frame; stop and abort after
              `search_timeout`, because turn-in-place also translates the
              chassis and an endless search walks the rover off the sand
    APPROACH  turn to face it, then close on it
    ARRIVED   stop once base_footprint is `standoff` metres from the plate,
              hold still for `dwell`, then take the next ID

Each marker is planted `standoff` metres beyond its waypoint by
gen_route_markers.py, so stopping `standoff` short of the plate parks the rover
on the waypoint. Change one of those numbers and you must change the other;
both come from config/route.yaml for exactly that reason. The standoff has a
floor: below about 0.85 m the tag drops out of the bottom of the camera frame,
so a tag lost within `arrive_margin` of the standoff is taken as arrival.

Why servo on the marker rather than plan to a coordinate: measured on this
rover, turn-in-place delivers about 20% of the commanded yaw rate and wheel
odometry over-reports yaw by roughly 3.6x, so anything that integrates
/odom heading walks off the map within a couple of turns. Bearing to a
detected tag is an absolute measurement that does not care what the wheels
claim, and the loop closes on it every frame. That is the whole reason this
works while the same route driven open-loop off odometry does not.

There is NO obstacle avoidance here. The legs in config/route.yaml are checked
for straight-line clearance by gen_route_markers.py against the boulders, the
column and the craters, and that check is the only thing keeping the rover off
them. Re-run it after any change to the layout.

    /cmd_vel          geometry_msgs/Twist, out
    /aruco/markers    aruco_msgs/MarkerArray, in
    /mission/state    std_msgs/String, out, one line per state change
"""

import math

import numpy as np
import rclpy
from aruco_msgs.msg import MarkerArray
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener


def quat_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)]])


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class MarkerMission(Node):

    SEARCH, APPROACH, ARRIVED, DONE, ABORTED = 'SEARCH', 'APPROACH', 'ARRIVED', 'DONE', 'ABORTED'
    #: Running an arm sequence at a waypoint. The wheels are stopped throughout:
    #: the arm leans on the ground hard enough to walk the rover 77 mm, and
    #: driving at the same time would make the dig geometry move under itself.
    WORKING = 'WORKING'

    def __init__(self):
        super().__init__('marker_mission')

        self.declare_parameter('route_ids', [4, 5, 6])
        self.declare_parameter('route_names', ['A', 'B', 'C'])
        # What each marker tells the rover to DO on arrival, index-aligned with
        # route_ids. An ArUco tag is a number, not a message, so the instruction
        # is this lookup keyed by ID -- which is also why a misdetected ID is
        # dangerous here in a way it was not before: it no longer just
        # mislocalises the rover, it makes it perform the wrong action.
        self.declare_parameter('route_actions', ['proceed', 'dig', 'dump'])
        self.declare_parameter('work_swing', [0.0, -1.047, 1.047])
        self.declare_parameter('arm', True)
        self.declare_parameter('waypoints_x', [0.0])
        self.declare_parameter('waypoints_y', [0.0])
        self.declare_parameter('standoff', 1.00)
        self.declare_parameter('base_frame', 'base_footprint')

        # Control. max_yaw_rate is deliberately high: this rover only realises
        # about a fifth of a commanded yaw rate, so a "reasonable" 0.3 rad/s
        # turns at 0.06 rad/s and a 90 degree turn takes half a minute.
        self.declare_parameter('max_speed', 0.30)
        self.declare_parameter('max_yaw_rate', 1.20)
        self.declare_parameter('min_yaw_rate', 0.35)
        self.declare_parameter('k_speed', 0.55)
        self.declare_parameter('k_yaw', 1.60)
        # Bearing past which the rover stops and rotates instead of arcing. Well
        # out at 1.20 rad (69 deg), because arcing is this platform's strong mode
        # and turn-in-place is both weak and a source of uncommanded translation.
        # See the control law in tick() for the measurements.
        self.declare_parameter('turn_only_bearing', 1.20)
        self.declare_parameter('align_tolerance', 0.30)   # kept: used by SEARCH re-acquire
        self.declare_parameter('search_yaw_rate', 0.90)

        # Timing and robustness.
        self.declare_parameter('dwell', 1.5)              # s stopped at a waypoint
        self.declare_parameter('lost_timeout', 1.5)       # s without a sighting
        self.declare_parameter('stall_timeout', 25.0)     # s with no range progress
        self.declare_parameter('waypoint_timeout', 150.0)  # s before giving up on a leg
        self.declare_parameter('search_timeout', 45.0)    # s of continuous SEARCH
        self.declare_parameter('arrive_margin', 0.15)     # m, see module docstring
        self.declare_parameter('confirm_frames', 3)       # sightings before believing one

        gp = self.get_parameter
        self.route_ids = [int(v) for v in gp('route_ids').value]
        self.route_names = [str(v) for v in gp('route_names').value]
        self.route_actions = [str(v) for v in gp('route_actions').value]
        self.work_swing = [float(v) for v in gp('work_swing').value]
        self.use_arm = bool(gp('arm').value)
        self.waypoints = list(zip(gp('waypoints_x').value, gp('waypoints_y').value))
        self.standoff = float(gp('standoff').value)
        self.base_frame = gp('base_frame').value
        self.max_speed = float(gp('max_speed').value)
        self.max_yaw_rate = float(gp('max_yaw_rate').value)
        self.min_yaw_rate = float(gp('min_yaw_rate').value)
        self.k_speed = float(gp('k_speed').value)
        self.k_yaw = float(gp('k_yaw').value)
        self.align_tolerance = float(gp('align_tolerance').value)
        self.turn_only_bearing = float(gp('turn_only_bearing').value)
        self.search_yaw_rate = float(gp('search_yaw_rate').value)
        self.dwell = float(gp('dwell').value)
        self.lost_timeout = float(gp('lost_timeout').value)
        self.stall_timeout = float(gp('stall_timeout').value)
        self.waypoint_timeout = float(gp('waypoint_timeout').value)
        self.search_timeout = float(gp('search_timeout').value)
        self.arrive_margin = float(gp('arrive_margin').value)
        self.confirm_frames = int(gp('confirm_frames').value)

        if len(self.route_names) != len(self.route_ids):
            self.route_names = [str(i) for i in self.route_ids]
        # A short list here would silently turn a dig into a proceed, so pad
        # rather than index past the end at the worst possible moment.
        while len(self.route_actions) < len(self.route_ids):
            self.route_actions.append('proceed')
        while len(self.work_swing) < len(self.route_ids):
            self.work_swing.append(0.0)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.camera_to_base = None    # (3x3 rotation, 3-vector), cached once

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', 10)
        self.create_subscription(MarkerArray, '/aruco/markers',
                                 self.on_markers, qos_profile_sensor_data)
        # Evaluation only. Nothing in the control path may read this: it does
        # not exist at competition. It is here to score the run, not to fly it.
        self.create_subscription(TFMessage, '/ground_truth/pose',
                                 self.on_ground_truth, qos_profile_sensor_data)
        self.ground_truth = None

        # The arm. Imported here rather than at module scope so the mission still
        # runs on a build without the arm scripts installed, with arm:=false.
        self.arm = None
        self.plans = []
        self.plan = None
        if self.use_arm:
            try:
                import arm_control
                self.arm_control = arm_control
                self.arm = arm_control.ArmCommander(self)
            except Exception as exc:                            # noqa: BLE001
                self.get_logger().warning(
                    f'arm unavailable ({exc}); running the route without it')
                self.use_arm = False
        self.stowed = False

        self.leg = 0
        self.state = self.SEARCH
        self.state_since = self.now()
        self.sightings = 0
        self.last_seen = None          # (time, bearing, range) of the target
        self.best_range = math.inf
        self.best_range_time = self.now()
        self.leg_started = self.now()
        self.search_direction = 1.0
        self.results = []

        self.create_timer(0.05, self.tick)
        self.announce(f'mission start: ids {self.route_ids} '
                      f'({" -> ".join(self.route_names)}), standoff {self.standoff:.2f} m')

    # ---- helpers ------------------------------------------------------------

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def announce(self, text):
        self.get_logger().info(text)
        self.state_pub.publish(String(data=text))

    def target_id(self):
        return self.route_ids[self.leg]

    def target_name(self):
        return self.route_names[self.leg]

    def target_action(self):
        return self.route_actions[self.leg]

    # ---- arm ---------------------------------------------------------------

    def arm_ready(self):
        """True once /joint_states has been heard, so a plan can be built."""
        return self.use_arm and self.arm is not None and self.arm.measured is not None

    def begin_work(self, action):
        """Build the arm plan for this marker's action. False if there is none.

        Returns False for 'proceed', for a missing arm, and for a plan that
        cannot be built -- an unreachable dig raises out of arm_kinematics
        rather than quietly clipping, and a route that cannot be worked should
        carry on driving rather than abort the whole run.
        """
        if action == 'proceed' or not self.arm_ready():
            return False
        swing = self.work_swing[self.leg]
        ac = self.arm_control
        try:
            if action == 'dig':
                # No live aiming here. --aim measures the grains off
                # dynamic_pose/info, which is GROUND TRUTH and does not exist at
                # competition, so it is a bench tool only. The mission digs where
                # the geometry says the material should be, and wears the arrival
                # error, which is the honest version of this.
                self.plans = ac.dig_sequence(self.arm, swing, 0.65, 0.40)
                self.plans.append(ac.pose_sequence(self.arm, ac.K.CARRY, name='carry'))
            elif action == 'dump':
                self.plans = ac.dump_sequence(self.arm, swing)
                self.plans.append(ac.pose_sequence(self.arm, ac.K.STOW, name='stow'))
            else:
                self.announce(f'unknown action {action!r} at {self.target_name()}; '
                              'proceeding')
                return False
        except ValueError as exc:
            self.announce(f'cannot {action} at {self.target_name()}: {exc}; proceeding')
            self.plans = []
            return False
        self.plan = None
        self.announce(f'{action} at {self.target_name()}, slew {swing:+.3f} rad')
        return True

    def step_work(self, now):
        """Advance the arm plan. True when the whole plan is finished."""
        if self.plan is None:
            if not self.plans:
                return True
            self.plan = self.plans.pop(0)
        if self.plan.update(now):
            if self.plan.failed:
                self.announce(f'arm sequence failed: {self.plan.failed}; '
                              'carrying on with the route')
                self.plans = []
                self.plan = None
                return True
            self.plan = None
            if not self.plans:
                return True
        return False

    def set_state(self, state):
        if state != self.state:
            self.state = state
            self.state_since = self.now()

    def publish(self, linear, angular):
        cmd = Twist()
        cmd.linear.x = float(linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)

    def stop(self):
        self.publish(0.0, 0.0)

    # ---- inputs -------------------------------------------------------------

    def on_ground_truth(self, msg):
        for transform in msg.transforms:
            if transform.child_frame_id.endswith('cac_rover'):
                t = transform.transform.translation
                self.ground_truth = (t.x, t.y)

    def lookup_camera_to_base(self, camera_frame):
        """Cache the fixed camera_optical_frame -> base_footprint transform."""
        if self.camera_to_base is not None:
            return True
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, camera_frame, rclpy.time.Time())
        except Exception:
            return False
        t = tf.transform.translation
        self.camera_to_base = (quat_to_matrix(tf.transform.rotation),
                               np.array([t.x, t.y, t.z]))
        self.get_logger().info(
            f'camera mount resolved: {camera_frame} -> {self.base_frame} '
            f'at ({t.x:.3f}, {t.y:.3f}, {t.z:.3f})')
        return True

    def on_markers(self, msg):
        if self.state in (self.DONE, self.ABORTED, self.WORKING):
            return
        if not self.lookup_camera_to_base(msg.header.frame_id):
            return
        rotation, translation = self.camera_to_base

        for marker in msg.markers:
            if marker.id != self.target_id():
                continue
            p = marker.pose.pose.position
            in_base = rotation @ np.array([p.x, p.y, p.z]) + translation
            bearing = math.atan2(in_base[1], in_base[0])
            planar_range = math.hypot(in_base[0], in_base[1])

            self.sightings += 1
            self.last_seen = (self.now(), bearing, planar_range)
            if planar_range < self.best_range - 0.05:
                self.best_range = planar_range
                self.best_range_time = self.now()
            self.search_direction = 1.0 if bearing >= 0.0 else -1.0
            return

    # ---- state machine ------------------------------------------------------

    def tick(self):
        if self.state in (self.DONE, self.ABORTED):
            self.stop()
            return

        now = self.now()
        if self.state_since == 0.0:
            # Constructed before the first /clock message: restart the timers
            # on sim time, or they would fire immediately.
            self.state_since = self.leg_started = self.best_range_time = now
        fresh = (self.last_seen is not None
                 and now - self.last_seen[0] < self.lost_timeout)

        if self.state == self.WORKING:
            # Wheels stopped the whole time the arm is working.
            self.stop()
            if self.step_work(now):
                self.finish_leg()
            return

        if self.state == self.ARRIVED:
            self.stop()
            if now - self.state_since >= self.dwell:
                if self.begin_work(self.target_action()):
                    self.set_state(self.WORKING)
                else:
                    self.finish_leg()
            return

        # Drive STOWED. The chassis underside is 0.05 m off the sand and the arm
        # reaches 1.5 m ahead when it is out, so driving with it deployed ploughs
        # the heightmap and can strike a marker post. Commanded once per leg
        # rather than every tick so it does not fight the arm's own trim.
        if self.arm_ready() and not self.stowed:
            try:
                self.arm.send(self.arm_control.K.STOW)
                self.stowed = True
                self.get_logger().info('arm stowed for driving')
            except ValueError as exc:
                self.get_logger().warning(f'could not stow the arm: {exc}')

        if now - self.leg_started > self.waypoint_timeout:
            self.abort(f'waypoint {self.target_name()} (id {self.target_id()}) not reached '
                       f'in {self.waypoint_timeout:.0f} s; closest approach '
                       f'{self.best_range:.2f} m against a {self.standoff:.2f} m standoff')
            return

        if not fresh or self.sightings < self.confirm_frames:
            if self.state == self.APPROACH and self.last_seen is not None \
                    and self.last_seen[2] <= self.standoff + self.arrive_margin:
                # Lost it at the bottom of the frame, not behind something.
                self.stop()
                self.set_state(self.ARRIVED)
                return
            if self.state != self.SEARCH:
                self.announce(f'lost tag {self.target_id()}, searching')
                self.sightings = 0
            self.set_state(self.SEARCH)
            if now - self.state_since > self.search_timeout:
                self.abort(f'tag {self.target_id()} ({self.target_name()}) not found '
                           f'after {self.search_timeout:.0f} s of searching; stopped rather '
                           'than keep turning, which drifts the rover')
                return
            self.publish(0.0, self.search_yaw_rate * self.search_direction)
            return

        _stamp, bearing, planar_range = self.last_seen

        if planar_range <= self.standoff:
            self.stop()
            self.set_state(self.ARRIVED)
            return

        if self.state != self.APPROACH:
            self.announce(f'tag {self.target_id()} ({self.target_name()}) acquired at '
                          f'{planar_range:.2f} m, bearing {math.degrees(bearing):+.0f} deg')
            self.set_state(self.APPROACH)

        if now - self.best_range_time > self.stall_timeout:
            self.get_logger().warning(
                f'no progress toward tag {self.target_id()} for '
                f'{self.stall_timeout:.0f} s, still {planar_range:.2f} m out; '
                'the rover may be stuck. Check ground truth, not /odom.')
            self.best_range_time = now

        yaw = clamp(self.k_yaw * bearing, -self.max_yaw_rate, self.max_yaw_rate)
        # Skid-steer here loses most of a small yaw command to stiction, so
        # anything worth commanding is commanded hard enough to actually turn.
        if 0.0 < abs(yaw) < self.min_yaw_rate:
            yaw = math.copysign(self.min_yaw_rate, yaw)

        # ARC TOWARD THE TARGET; DO NOT STOP AND SPIN.
        #
        # This used to gate driving on alignment: anything past align_tolerance
        # (0.30 rad) got pure turn-in-place. That is exactly backwards for this
        # rover. Measured 2026-10-03 against ground truth, arm stowed:
        #
        #     arc, 0.2 m/s with -0.5 rad/s   yaw 96%, distance 102%
        #     turn in place, +-0.9 rad/s     yaw 48-53%, and it SLIDES the
        #                                    chassis 0.31-0.53 m per attempt
        #
        # Turning in place is both the weaker mode and an uncontrolled
        # translation, so the gate produced a limit cycle: the rover span to
        # reduce a bearing, slid sideways while spinning, ended up at much the
        # same bearing, and never drove. Observed directly on the leg to B, where
        # it sat 3.33 m out and reported no progress five times before the
        # waypoint timeout killed the leg.
        #
        # Forward speed is now SCALED by alignment instead of gated by it, so the
        # rover curves onto the bearing using its strongest mode. Pure rotation is
        # kept only for a target that is nearly abeam, where there is no useful
        # forward component to arc along.
        reach = clamp(self.k_speed * (planar_range - self.standoff), 0.05, self.max_speed)
        if abs(bearing) > self.turn_only_bearing:
            self.publish(0.0, yaw)
        else:
            self.publish(reach * max(0.0, math.cos(bearing)), yaw)

    def finish_leg(self):
        name, marker_id = self.target_name(), self.target_id()
        detail = ''
        if self.ground_truth is not None and self.leg < len(self.waypoints):
            wx, wy = self.waypoints[self.leg]
            gx, gy = self.ground_truth
            detail = (f'; ground truth ({gx:.2f}, {gy:.2f}) vs waypoint ({wx:.2f}, {wy:.2f}), '
                      f'error {math.hypot(gx - wx, gy - wy):.2f} m')
            self.results.append((name, (gx, gy), (wx, wy)))
        self.announce(f'reached {name} (tag {marker_id}){detail}')

        self.leg += 1
        if self.leg >= len(self.route_ids):
            self.stop()
            self.set_state(self.DONE)
            self.announce('route complete: ' + ' -> '.join(self.route_names))
            for name, (gx, gy), (wx, wy) in self.results:
                self.get_logger().info(
                    f'  {name}: reached ({gx:.2f}, {gy:.2f}), '
                    f'target ({wx:.2f}, {wy:.2f}), error {math.hypot(gx - wx, gy - wy):.2f} m')
            return

        self.sightings = 0
        self.last_seen = None
        self.stowed = False          # re-stow before driving the next leg
        self.best_range = math.inf
        self.best_range_time = self.now()
        self.leg_started = self.now()
        self.set_state(self.SEARCH)
        self.announce(f'next: {self.target_name()} (tag {self.target_id()})')

    def abort(self, reason):
        self.stop()
        self.set_state(self.ABORTED)
        self.announce(f'ABORTED: {reason}')


def main():
    rclpy.init()
    node = MarkerMission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
