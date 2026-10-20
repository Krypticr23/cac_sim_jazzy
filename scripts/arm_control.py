#!/usr/bin/env python3
"""
Drive the excavator arm: named poses, and the dig and dump sequences.

Used two ways. As a library, by marker_mission.py, which steps a sequence from
its own 20 Hz timer. As a command line, for iterating on the arm with the GUI
up, which is what the dig trajectory needed and never had:

    ros2 launch cac_sim sim.launch.py sand:=true          # terminal 1
    python3 scripts/arm_control.py report                 # where is it now
    python3 scripts/arm_control.py stow
    python3 scripts/arm_control.py dig                    # full dig, then carry
    python3 scripts/arm_control.py dump
    python3 scripts/arm_control.py pose 1.047 0.2 -0.5 0.3
    python3 scripts/arm_control.py cycle --loops 3        # dig, carry, dump, repeat

    /arm/{swing,boom,stick,bucket}_cmd   std_msgs/Float64, out, radians
    /joint_states                        sensor_msgs/JointState, in
    /arm/state                           std_msgs/String, out, one line per phase

ALL GEOMETRY LIVES IN arm_kinematics.py. Nothing here invents an angle; this
file is the ROS plumbing and the timing, and it refuses to publish a pose that
module rejects. Run that module's check mode to see the reach and clearance
tables every pose came from.

THREE THINGS THAT MAKE OR BREAK A SEQUENCE
==========================================
WAIT FOR THE JOINTS, DO NOT JUST SEND SETPOINTS. The arm joints are gz
JointPositionController instances, i.e. PID loops, and they track a step to
about 0.15 rad in free space and worse under load. Streaming a dig stroke at a
fixed rate therefore plays the stroke the planner intended at an arm that is
somewhere else entirely: the teeth that was supposed to stay 12 mm off the ground
rides 10 cm above it and the bucket comes up empty, which looks exactly like a
physics problem. Every waypoint here is confirmed against /joint_states before
the next one goes out, with a per-waypoint timeout so a jammed joint ends the
sequence instead of hanging the mission.

TRIM THE RESIDUAL, DO NOT JUST TIGHTEN THE TOLERANCE. Even with the joint gains
raised, individual joints settle at a small offset their own integrator will not
remove: measured, the bucket joint held -0.066 rad at a mid-approach pose, and it
was against gravity, so no amount of waiting fixed it. Sequence therefore retries
a waypoint with an outer trim, folding the residual back into what it asks for,
which is the standard answer to steady-state droop in a position-controlled joint
and does not care what caused it. A waypoint only fails after RETRIES of that.

RATE LIMIT THE CUT. The cut is the one phase where speed changes the outcome:
drag the tray through the chunks faster than they can roll up onto the floor
and it bats them aside instead. `cut_speed` is metres of teeth travel per second
and is deliberately slow.
"""

import argparse
import math
import sys

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String

import arm_kinematics as K

JOINTS = ('arm_swing_joint', 'arm_boom_joint', 'arm_stick_joint', 'arm_bucket_joint')
TOPICS = ('/arm/swing_cmd', '/arm/boom_cmd', '/arm/stick_cmd', '/arm/bucket_cmd')

#: The mouth plate. Kept OUT of the pose tuple on purpose: it is not part of the
#: arm's reach and arm_kinematics.py knows nothing about it, so threading it
#: through every waypoint would couple two unrelated things. It moves at phase
#: boundaries instead, which is also when a real one would.
DOOR_TOPIC = '/arm/door_cmd'
DOOR_JOINT = 'arm_door_joint'
DOOR_OPEN = 0.05      # folded forward, flat, an extension of the floor
DOOR_SHUT = -1.70     # swung up across the mouth


#: Tracking tolerance, radians, for calling a waypoint reached.
#:
#: This was 0.08 and that was too loose to dig with. 0.074 rad of boom error is
#: about 50 mm at the teeth, so a bucket commanded to graze the terrain sat at
#: 63 mm, which is above the 0.07 m sand chunks: the bucket rode over the
#: material and lifted empty. Raising the joint gains (see the
#: JointPositionController blocks in rover.urdf.xacro) brought steady-state
#: error from as much as 0.148 rad down to under 0.008 everywhere, which is
#: about 5 mm at the teeth, so the tolerance can now be tight enough to mean
#: something.
DEFAULT_TOLERANCE = 0.02

#: Per-joint tolerance, radians, in JOINTS order: swing, boom, stick, bucket.
#:
#: NOT ONE NUMBER, BECAUSE A RADIAN IS NOT WORTH THE SAME AT EVERY JOINT. What
#: the dig actually needs is the TEETH within about 10 mm of their commanded
#: height, and each joint converts its own error into teeth error through its own
#: lever arm:
#:
#:     boom    about 0.95 m to the teeth  ->  0.010 rad is 10 mm
#:     stick   about 0.59 m               ->  0.017 rad is 10 mm
#:     bucket  0.35 m (the curl arc)      ->  0.028 rad is 10 mm
#:
#: So the boom has to be held four times tighter than the bucket to buy the same
#: thing. The swing is looser again and for a different reason: it rotates the
#: whole working plane, so its error is LATERAL, and 0.05 rad at a 0.95 m reach
#: is 48 mm of sideways offset that the 0.30 m tray mouth absorbs.
#:
#: Using one scalar for all four has to satisfy the tightest, and it cost two
#: runs: at 0.08 the boom droop let the tray ride over the chunks, and at 0.02
#: the bucket's own 0.022 rad residual aborted the sequence while contributing
#: only 5 mm of lip error.
#: The bucket is 0.06 rather than the 0.040 its lever arm suggests. Once the
#: entry waypoint moved into the paced phase, the last pose that CONVERGES is the
#: hover, 0.10 m clear of the ground, and the depth at the cut comes from the trim
#: the hover established rather than from the bucket angle at any one waypoint.
#: Measured: the bucket joint sits at about -0.044 rad in free space and hunts
#: either side of 0.040 for seven retries, aborting sequences, while the depth
#: actually achieved at the cut was 0.481 m against a commanded 0.4826, i.e.
#: 1.6 mm. Holding the bucket to a tolerance that is not what sets the depth
#: bought nothing and cost runs.
JOINT_TOLERANCE = (0.05, 0.010, 0.017, 0.060)


class ArmCommander:
    """Publishes joint targets and reports what the arm has actually reached."""

    def __init__(self, node, tolerance=None):
        self.node = node
        self.tolerance = tuple(tolerance) if hasattr(tolerance, '__len__') else (
            JOINT_TOLERANCE if tolerance is None else (tolerance,) * 4)
        self.pubs = [node.create_publisher(Float64, t, 10) for t in TOPICS]
        self.door_pub = node.create_publisher(Float64, DOOR_TOPIC, 10)
        self.door = None
        # Hands the load over from the scripted gripper to the shut plate. See
        # HandOver for why that transfer is the point of the plate.
        self.grip_pub = node.create_publisher(Bool, '/sand/grip', 10)
        self.state_pub = node.create_publisher(String, '/arm/state', 10)
        self.measured = None          # (swing, boom, stick, bucket) or None
        self.commanded = None
        node.create_subscription(JointState, '/joint_states',
                                 self._on_joints, qos_profile_sensor_data)

    def _on_joints(self, msg):
        try:
            idx = [msg.name.index(j) for j in JOINTS]
        except ValueError:
            return                    # wheels-only message, or published before the arm
        self.measured = tuple(msg.position[i] for i in idx)
        if DOOR_JOINT in msg.name:
            self.door = msg.position[msg.name.index(DOOR_JOINT)]

    def announce(self, text):
        self.node.get_logger().info(text)
        self.state_pub.publish(String(data=text))

    def send(self, pose, trim=(0.0, 0.0, 0.0, 0.0)):
        """Publish a joint target, offset by `trim`. Refuses a pose the geometry rejects.

        `trim` is the outer correction described on Sequence.retries: the target
        the joint is ASKED for moves, while `commanded` keeps the target it is
        judged against, because the point of the trim is to make the measured
        angle match the planned one.
        """
        problems = K.pose_problems(*pose)
        if problems:
            raise ValueError('refusing to command '
                             + ' '.join(f'{v:+.3f}' for v in pose)
                             + ': ' + '; '.join(problems))
        for pub, value, offset in zip(self.pubs, pose, trim):
            pub.publish(Float64(data=float(value + offset)))
        self.commanded = tuple(pose)

    def error(self):
        """Worst tracking error as a fraction of that joint's own tolerance.

        Reported as a fraction so one number covers four different tolerances;
        anything at or under 1.0 counts as reached.
        """
        if self.measured is None or self.commanded is None:
            return None
        return max(abs(m - c) / t
                   for m, c, t in zip(self.measured, self.commanded, self.tolerance))

    def errors(self):
        if self.measured is None or self.commanded is None:
            return None
        return tuple(m - c for m, c in zip(self.measured, self.commanded))

    def reached(self):
        err = self.error()
        return err is not None and err <= 1.0

    def report(self):
        if self.measured is None:
            return 'no /joint_states for the arm yet'
        swing, boom, stick, bucket = self.measured
        teeth = K.chain_xyz(*self.measured)[-1]
        return (f'swing {swing:+.3f} boom {boom:+.3f} stick {stick:+.3f} '
                f'bucket {bucket:+.3f} | tilt {boom + stick + bucket:+.3f} | '
                f'teeth in base_link ({teeth[0]:+.3f}, {teeth[1]:+.3f}, {teeth[2]:+.3f}) | '
                f'ground {K.ground_clearance(boom, stick, bucket):+.3f} '
                f'wheel {K.wheel_gap(*self.measured):+.3f}')


class Sequence:
    """A list of (label, pose) stepped one waypoint at a time, with timeouts.

    Driven by repeated update(now) calls from whatever timer the caller already
    has, so it composes with a mission state machine instead of blocking it.
    """

    #: Retries per waypoint before the sequence gives up, each one applying a
    #: trim. See the class docstring.
    #:
    #: Six rather than three because the FIRST waypoint of a sequence starts with
    #: no trim at all and has to discover it, while every later waypoint inherits
    #: a trim that is already close. With TRIM_GAIN at 0.5 a persistent bias takes
    #: three or four retries to come inside tolerance from cold; the bucket joint
    #: carries about -0.05 rad of it and was reproducibly failing on attempt 4.
    RETRIES = 6

    #: Fraction of the residual error folded into the trim on each retry.
    #:
    #: Well under 1. At 0.9 the loop overshot and hunted: measured on the bucket
    #: joint, successive retries gave -0.088, then -0.059, then -0.019, then back
    #: out to -0.044, straddling the tolerance instead of converging. 0.5 trades a
    #: retry for monotone convergence, and retries are cheap next to a failed dig.
    TRIM_GAIN = 0.5

    def __init__(self, arm, waypoints, settle=0.15, timeout=4.0, name='sequence',
                 paced=None, trim_source=None):
        self.arm = arm
        self.waypoints = list(waypoints)
        self.settle = settle          # s held after a waypoint is reached
        self.timeout = timeout        # s before giving up on one attempt
        self.name = name
        self.index = -1
        self.sent_at = None
        self.reached_at = None
        self.failed = None
        self.trim = [0.0, 0.0, 0.0, 0.0]
        #: Another Sequence to inherit the trim from when this one starts.
        #:
        #: A paced phase cannot discover its own trim, because it never waits long
        #: enough to measure a residual. It must be handed the one the preceding
        #: convergence phase already paid for. Without this the cut starts from
        #: zero trim and immediately gives back the depth the approach earned.
        self.trim_source = trim_source
        self.attempt = 0
        #: Seconds per waypoint when the phase is PACED instead of convergence
        #: gated. None means wait for the joints.
        self.paced = paced

    @property
    def done(self):
        return self.failed is not None or self.index >= len(self.waypoints)

    @property
    def settled_trim(self):
        return tuple(self.trim)

    def update(self, now):
        """Advance the sequence. Returns True once it is finished or has failed."""
        if self.done:
            return True
        if self.index < 0:
            self.index = 0
            if self.trim_source is not None:
                self.trim = list(self.trim_source.settled_trim)
            self._send(now)
            return False

        if self.paced is not None:
            # PACED: advance on the clock and do not wait for convergence.
            #
            # Waiting is wrong once the bucket is in the material. In contact the
            # arm is a force-limited device, not a position-limited one: measured
            # during a cut, the boom sat 0.110 rad off its target with the trim
            # oscillating between +0.096 and -0.120, which is the signature of
            # pushing against a hard constraint rather than of a joint that needs
            # another moment. Gating the cut on position convergence cannot
            # succeed, and a real excavator does not do it either; it feeds the
            # bucket through the material at a rate. The free-space phases still
            # converge, because there the tolerance is both meaningful and
            # achievable.
            if now - self.sent_at >= self.paced:
                self.index += 1
                self.attempt = 0
                if self.index >= len(self.waypoints):
                    self.arm.announce(f'{self.name}: complete (paced)')
                    return True
                self._send(now)
            return False

        if self.reached_at is None:
            if self.arm.reached():
                self.reached_at = now
            elif now - self.sent_at > self.timeout:
                errs = self.arm.errors()
                if errs is not None and self.attempt < self.RETRIES:
                    # Fold the residual into the trim and ask again. This is the
                    # whole point of RETRIES: the joint is not stuck, it is
                    # sitting at an offset its own integrator will not remove.
                    for j in range(len(self.trim)):
                        self.trim[j] -= errs[j] * self.TRIM_GAIN
                    self.attempt += 1
                    self._send(now, retry=True)
                    return False
                self.failed = (f'{self.name}: joint did not reach '
                               f'{self.waypoints[self.index][0]} after '
                               f'{self.attempt + 1} attempts'
                               + (', errors swing/boom/stick/bucket '
                                  + ' '.join(f'{e:+.3f}' for e in errs)
                                  + ' rad against tolerances '
                                  + ' '.join(f'{t:.3f}' for t in self.arm.tolerance)
                                  if errs is not None else ', no /joint_states'))
                self.arm.announce('ABORTED ' + self.failed)
                return True
            return False

        if now - self.reached_at < self.settle:
            return False
        self.index += 1
        self.attempt = 0
        if self.index >= len(self.waypoints):
            self.arm.announce(f'{self.name}: complete, trim '
                              + ' '.join(f'{t:+.3f}' for t in self.trim))
            return True
        self._send(now)
        return False

    def _send(self, now, retry=False):
        label, pose = self.waypoints[self.index]
        try:
            self.arm.send(pose, self.trim)
        except ValueError as exc:
            self.failed = f'{self.name}: {exc}'
            self.arm.announce('ABORTED ' + self.failed)
            return
        self.sent_at = now
        self.reached_at = None
        if retry:
            self.arm.announce(f'{self.name}: {label} retry {self.attempt}, trim '
                              + ' '.join(f'{t:+.3f}' for t in self.trim))
        elif self.index == 0 or label.endswith('/1') or '/' not in label:
            self.arm.announce(f'{self.name}: {label}')


def _timed(traj):
    return [(label, tuple(pose)) for label, *pose in traj]


class HandOver:
    """Release the scripted hold once the plate is shut, so PHYSICS carries the load.

    This is the division of labour the mouth plate buys, and it is worth stating
    exactly. Capture cannot be physical here: a blade sliding along rigid ground
    cannot get beneath material resting on it, which is why sand_gripper.py exists
    at all. RETENTION can be physical, because once grains are inside a box whose
    mouth is shut, holding them in is just geometry.

    So the script does the instant of pickup and nothing else. The moment the
    plate closes, the hold is dropped and the grains are on their own: they ride
    the drive, they get jolted by the terrain, and they come out at the dump
    because the plate opens. If they fall out, that is a real result about the
    bucket and worth seeing, not something papered over.
    """

    def __init__(self, arm, hold, name='handover'):
        self.arm = arm
        self.hold = hold
        self.name = name
        self.failed = None
        self.sent = False

    def update(self, now):
        if not self.sent:
            self.arm.grip_pub.publish(Bool(data=bool(self.hold)))
            self.arm.announce(f'{self.name}: '
                              + ('scripted capture armed' if self.hold else
                                 'released to the plate; the load is on physics now'))
            self.sent = True
        return True


class DoorMove:
    """Drive the mouth plate, as a one-step plan that composes with Sequence.

    Has the same surface as Sequence (name, failed, update) so the mission and the
    CLI can hold a mixed list of plans without caring which is which.
    """

    def __init__(self, arm, angle, name='door', tolerance=0.12, timeout=6.0):
        self.arm = arm
        self.angle = angle
        self.name = name
        self.tolerance = tolerance
        self.timeout = timeout
        self.failed = None
        self.sent_at = None

    def update(self, now):
        if self.sent_at is None:
            self.sent_at = now
            self.arm.door_pub.publish(Float64(data=float(self.angle)))
            self.arm.announce(f'{self.name}: '
                              + ('shut' if self.angle < -0.5 else 'open'))
        self.arm.door_pub.publish(Float64(data=float(self.angle)))
        if self.arm.door is not None and abs(self.arm.door - self.angle) <= self.tolerance:
            return True
        if now - self.sent_at > self.timeout:
            # Not a failure worth stopping for: a plate that did not quite reach
            # its stop still holds a load, and aborting a dig over it would throw
            # the load away to fix a cosmetic problem.
            self.arm.announce(f'{self.name}: did not reach {self.angle:+.2f} in '
                              f'{self.timeout:.0f} s; carrying on')
            return True
        return False


def _with_approach(arm, waypoints, steps=8):
    """Prepend an interpolated move from wherever the arm is to the first waypoint.

    Without this the first waypoint of a dig is an arbitrarily large step from
    whatever pose the arm happens to be in, and with a tight tolerance it simply
    times out: measured, a jump from the calibration pose to the dig hover left
    0.043 rad after 4 s and aborted the sequence. Interpolating keeps every step
    small enough that the per-waypoint timeout means "a joint is stuck" rather
    than "that was a long way to go".
    """
    start = arm.commanded or arm.measured or K.STOW
    target = waypoints[0][1]
    lead = [(f'approach {i}/{steps}',
             tuple(s + (g - s) * i / steps for s, g in zip(start, target)))
            for i in range(1, steps)]
    return lead + waypoints


def pose_sequence(arm, pose, name='move', steps=6, **kw):
    """Interpolate from the last command to `pose` so nothing moves in one step.

    A single large step is what makes the arm visibly fling: the PID sees a
    1.5 rad error and saturates. Joint-space interpolation keeps every step
    inside the tracking tolerance, which is also what makes the timeouts
    meaningful.
    """
    start = arm.commanded or arm.measured or K.STOW
    way = []
    for i in range(1, steps + 1):
        f = i / steps
        way.append((f'{name} {i}/{steps}',
                    tuple(s + (g - s) * f for s, g in zip(start, pose))))
    return Sequence(arm, way, name=name, **kw)


#: Seconds per waypoint through the material. The cut is 18 waypoints over the
#: drag, so 0.8 s each paces a 0.25 m cut at about 0.02 m/s.
#:
#: Two separate reasons this is slow, and the second is the one that was measured.
#:
#: Physically, drag the tray through the chunks faster than they can roll up onto
#: the floor and it bats them aside instead of collecting them.
#:
#: Mechanically, a paced phase does not wait for the joints, so whatever lag the
#: controllers carry becomes position error. At 0.35 s per waypoint the boom and
#: stick lagged enough to lift the bucket 105 mm: the plunge put the teeth on the
#: ground and Gazebo confirmed it to 1.5 mm, then the cut ran and the teeth rode
#: 100 mm high, clean over the material. The cut has to be slow enough that lag
#: stays small, because nothing else is holding the depth.
CUT_PACE = 0.8


def dig_sequence(arm, swing, teeth_from, teeth_to, name='dig', pace=CUT_PACE, **kw):
    """Two sequences: converge on the plunge, then pace everything in contact.

    Returned as a list because the split is the point. The hover and plunge happen
    in free space, where waiting for the joints is both possible and necessary --
    that is what puts the teeth on the ground rather than 60 mm above it. From the
    first drag waypoint on the bucket is in material, and there waiting cannot
    work: the arm is force-limited, and gating on position convergence just
    oscillates against a hard constraint.
    """
    traj = _timed(K.dig_trajectory(swing, teeth_from, teeth_to))
    split = next(i for i, (label, _) in enumerate(traj) if label.startswith('drag'))
    free, contact = traj[:split], traj[split:]
    approach = Sequence(arm, _with_approach(arm, free), name=name + ' approach', **kw)
    cut = Sequence(arm, contact, name=name + ' cut', paced=pace,
                   trim_source=approach, **kw)
    # Open through the approach and the cut so the plate is flat in front of the
    # teeth and not a wall being dragged through the bed; shut once the cut is
    # done, which is what turns the scoop into a closed box for the carry.
    return [DoorMove(arm, DOOR_OPEN, name=name + ' door open'),
            HandOver(arm, True, name=name + ' grip'),
            approach, cut,
            DoorMove(arm, DOOR_SHUT, name=name + ' door shut'),
            HandOver(arm, False, name=name + ' handover')]


def dump_sequence(arm, swing, teeth_r=0.80, teeth_z=0.45, name='dump',
                  pace=CUT_PACE, **kw):
    """Converge on the presented pose, then pace the opening."""
    traj = _timed(K.dump_trajectory(swing, teeth_r, teeth_z))
    present = Sequence(arm, _with_approach(arm, traj[:1]), name=name + ' present', **kw)
    # The plate has to come down before the scoop tips, or the load is simply
    # held in against a closed door and the dump does nothing.
    return [present,
            DoorMove(arm, DOOR_OPEN, name=name + ' door open'),
            Sequence(arm, traj[1:], name=name + ' tip', paced=pace,
                     trim_source=present, **kw)]


# ---------------------------------------------------------------------------
# Command line, for iterating with the GUI up
# ---------------------------------------------------------------------------

#: Every timeout and pace in this file is in SIM seconds, so these nodes are
#: clocked by /clock and not by the wall. With 24 sand grains the arena runs at
#: RTF 0.30, where a wall-clock 0.8 s pace advances the cut by 0.24 s of sim time:
#: nearly four times too fast, which brings straight back the controller lag that
#: was lifting the bucket 105 mm. It did not matter while the sim ran at RTF 1.0
#: with four spheres in it, which is exactly how this kind of bug stays hidden
#: until the scene gets heavier.
SIM_TIME = [Parameter('use_sim_time', Parameter.Type.BOOL, True)]


class ArmCli(Node):

    def __init__(self, plan_factory, once, tolerance=DEFAULT_TOLERANCE):
        super().__init__('arm_control', parameter_overrides=SIM_TIME)
        self.arm = ArmCommander(self, tolerance=tolerance)
        self.plan_factory = plan_factory
        self.once = once
        self.plans = None
        self.current = None
        self.create_timer(0.05, self.tick)
        self.waited = 0

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def tick(self):
        if self.plans is None:
            # Nothing can be planned before the arm's actual pose is known, and
            # /joint_states is not available the instant the node comes up.
            if self.arm.measured is None:
                self.waited += 1
                if self.waited == 60:
                    self.get_logger().warning(
                        'still no /joint_states after 3 s. Is sim.launch.py up, and is '
                        'the bridge running? The arm topics are ROS to Gazebo only, so '
                        'they accept publications whether or not anything is listening.')
                return
            self.get_logger().info('arm at ' + self.arm.report())
            try:
                self.plans = list(self.plan_factory(self.arm))
            except ValueError as exc:
                self.get_logger().error(str(exc))
                raise SystemExit(1)
            if self.once:
                self.get_logger().info('planned: '
                                       + ', '.join(p.name for p in self.plans))
        if self.current is None:
            if not self.plans:
                self.get_logger().info('finished. arm at ' + self.arm.report())
                raise SystemExit(0)
            self.current = self.plans.pop(0)
        if self.current.update(self.now()):
            if self.current.failed:
                raise SystemExit(1)
            self.current = None


def aim_at_sand(arm, swing, margin=0.08, world='cac_arena'):
    """Measure where the grains ACTUALLY are and return (teeth_from, teeth_to).

    The authored bed and the real one drift apart, and not by a little. Measured
    on one run the bed moved from 0.42-0.66 m of the swing axis to 0.32-0.55: the
    grains settle and spread, and the rover itself walked 77 mm when the arm
    swung out and leaned on the ground, which carries the swing axis with it. A
    cut aimed at the authored numbers then spends most of its stroke in clean
    ground beside the pile, which looks exactly like a dig that cannot pick
    anything up.

    So the cut is aimed at the material, every time, from the same pose data
    sand_score.py uses. Returns None if nothing can be measured, and the caller
    falls back to its defaults rather than guessing.
    """
    import sand_score
    try:
        poses = sand_score.read_poses(world)
    except Exception:                                          # noqa: BLE001
        return None
    rover = poses.get('cac_rover')
    if not rover:
        return None
    (rx, ry, _), (qx, qy, qz, qw) = rover
    # The swing axis is PIVOT_X ahead of base_footprint along the rover's HEADING,
    # which is not the world x axis the moment the rover turns. Assuming yaw 0
    # works at spawn and silently aims the cut somewhere else on every later leg.
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    axis = (rx + K.PIVOT_X * math.cos(yaw), ry + K.PIVOT_X * math.sin(yaw))
    # Grain bearings are measured in the rover frame, so the work slew means the
    # same thing here as it does to the arm.
    swing_world = yaw + swing
    radii = []
    for name, pose in poses.items():
        if not name.startswith('sand_') or name == 'sand_pile':
            continue
        gx, gy, _ = pose[0]
        bearing = math.atan2(gy - axis[1], gx - axis[0])
        # only grains the tray's own width can actually take
        off = math.atan2(math.sin(bearing - swing_world), math.cos(bearing - swing_world))
        if abs(off) > 0.28:
            continue
        radii.append(math.hypot(gx - axis[0], gy - axis[1]))
    if len(radii) < 3:
        return None
    return max(radii) + margin, max(min(radii) - margin, 0.30)


def _plans_for(args):
    def factory(arm):
        out = []
        for _ in range(args.loops):
            if args.action in ('stow', 'cycle'):
                out.append(pose_sequence(arm, K.STOW, name='stow'))
            if args.action in ('carry',):
                out.append(pose_sequence(arm, K.CARRY, name='carry'))
            if args.action in ('dig', 'cycle'):
                teeth_from, teeth_to = args.teeth_from, args.teeth_to
                if args.aim:
                    aimed = aim_at_sand(arm, args.swing)
                    if aimed:
                        teeth_from, teeth_to = aimed
                        arm.announce(f'aimed at the measured bed: teeth '
                                     f'{teeth_from:.2f} -> {teeth_to:.2f} m')
                    else:
                        arm.announce('could not measure the bed; using the defaults')
                out.extend(dig_sequence(arm, args.swing, teeth_from, teeth_to,
                                        pace=args.pace))
                out.append(pose_sequence(arm, K.CARRY, name='carry'))
            if args.action in ('dump', 'cycle'):
                out.extend(dump_sequence(arm, args.dump_swing, pace=args.pace))
                out.append(pose_sequence(arm, K.STOW, name='stow'))
            if args.action == 'pose':
                out.append(pose_sequence(arm, tuple(args.angles), name='pose'))
        return out
    return factory


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('report', 'stow', 'carry', 'dig', 'dump',
                                       'pose', 'cycle'))
    ap.add_argument('angles', nargs='*', type=float,
                    help='for `pose`: swing boom stick bucket, radians')
    ap.add_argument('--swing', type=float, default=1.047, help='dig slew, rad')
    ap.add_argument('--dump-swing', type=float, default=-1.047, help='dump slew, rad')

    ap.add_argument('--teeth-from', type=float, default=0.65,
                    help='far end of the cut, m from the swing axis. The backhoe drags '
                         'INWARD, so this is where the teeth are planted')
    ap.add_argument('--teeth-to', type=float, default=0.40,
                    help='near end of the cut, m from the swing axis')
    ap.add_argument('--aim', action='store_true', default=True,
                    help='aim the cut at where the grains actually are, measured live. '
                         'On by default; see aim_at_sand for why the authored bed is '
                         'not good enough')
    ap.add_argument('--no-aim', dest='aim', action='store_false')
    ap.add_argument('--loops', type=int, default=1)
    ap.add_argument('--pace', type=float, default=CUT_PACE,
                    help='seconds per waypoint through the material, see CUT_PACE')
    ap.add_argument('--tolerance', type=float, default=None,
                    help='override every joint tolerance with one value, rad. '
                         f'The default is per joint: {JOINT_TOLERANCE}')
    args = ap.parse_args()

    if args.action == 'pose' and len(args.angles) != 4:
        ap.error('pose needs four angles: swing boom stick bucket')
    if args.action == 'pose':
        problems = K.pose_problems(*args.angles)
        if problems:
            print('that pose is rejected by arm_kinematics.py:', file=sys.stderr)
            for problem in problems:
                print('  ' + problem, file=sys.stderr)
            raise SystemExit(1)

    rclpy.init()
    if args.action == 'report':
        node = Node('arm_report', parameter_overrides=SIM_TIME)
        arm = ArmCommander(node)
        # Spin a bounded number of times rather than against a clock deadline.
        # The node is on SIM time, so get_clock() reads 0 until the first /clock
        # message lands and then jumps to whatever the sim is at. A deadline of
        # "now + 5" computed before that first message is therefore 5.0, and the
        # very next read is already past it, so the wait gave up instantly and
        # reported no /joint_states on a perfectly healthy sim.
        for _ in range(400):
            if arm.measured is not None:
                break
            rclpy.spin_once(node, timeout_sec=0.05)
        print(arm.report())
        node.destroy_node()
        rclpy.shutdown()
        return

    node = ArmCli(_plans_for(args), once=True, tolerance=args.tolerance)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
