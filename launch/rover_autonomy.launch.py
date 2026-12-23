#!/usr/bin/env python3
"""
The sim's FULL-AUTONOMY stack on the REAL cac_bot (Jetson Orin Nano: JetPack 7.2 + Jazzy, or JetPack 6 + Humble):
the same nodes autonomy.launch.py runs in Gazebo, on the real sensors and the
team's ESP32 drive link, on the wall clock.

    # 1. bring-up only: sensors, bridge, RTAB-Map, Nav2, localizer, craters
    #    (drive with teleop; watch /localization/status and /crater/status)
    ros2 launch cac_sim rover_autonomy.launch.py camera_height:=0.42 camera_pitch_deg:=0 \\
        lidar_height:=0.55

    # 2. the mission, wheels only (no arm on the link): anchor, Nav2 legs, pile finder
    ros2 launch cac_sim rover_autonomy.launch.py ... mission:=true
    # ... with the 4-servo arm (bot_arm; zero and trim it first, bot_arm README):
    #     dig, curl, dump into the hopper, carry, unload, as autonomy.launch.py arm:=servo
    ros2 launch cac_sim rover_autonomy.launch.py ... arm:=servo arm_backend:=serial \\
        arm_port:=/dev/ttyUSB1 mission:=true
    # ... the same, with no pile built: face x 7.6, lane y 2.5 (arena metres)
    ros2 launch cac_sim rover_autonomy.launch.py ... mission:=true pile:=7.6,2.5

    # stop the wheels at any time (the bridge holds them until false):
    ros2 topic pub --once /estop std_msgs/msg/Bool '{data: true}'

What runs
  rover_real.launch.py   (RPLidar unless lidar:=off), rover_bridge.py (/cmd_vel -> ESP32 DRIVE, /odom),
                         RealSense (colour, aligned depth, IMU -> madgwick -> /imu/data),
                         robot_state_publisher (cac_bot + the measured mounts),
                         depth_wall_mask.py (depth with the walls blanked, /masked/depth),
                         RTAB-Map + EKF, Nav2 with STVL and the colour clouds
  marker_localizer.py    arena -> map from the start-zone ArUco tags (the RealSense colour)
  crater_detector.py     /crater/points from /nav/rgb_cloud
  arena_keepout.py       the wall band as obstacles, arena frame
  safety_monitor.py      stuck / tilt / localisation jumps -> /safety/status
  autonomous_mission.py  mission:=true only; --real --drive-only (see its docstring),
                         or --real --arm servo with arm:=servo
  bot_arm servo_driver   arm:=servo only: /arm/pose -> the 4 servos (arm_backend,
                         arm_port); publishes the arm joints on /joint_states for the
                         URDF. The hopper GATE has no servo yet: the mission's gate
                         commands (/hopper/gate_cmd) reach nothing on this robot

Defaults (2026-12-21): the camera does the work, the lidar only backs it up
(lidar:=assist; the 2027 wall rule, see depth_wall_mask.py): wheel odometry
from the v2 board's encoders + the D435i gyro (odom_source wheel), the map
from the wall-masked depth, the slip check from the camera with the
wall-masked scan as a backup when the camera judges nothing. A missing or
stale lidar is ignored. swap_sides + both inverts (the real wiring), profile jetson.
THE SWITCH:  lidar:=off   no lidar at all
             lidar:=assist (default) as above
             lidar:=full  the 2026-11-29 bring-up setup (odom_source:=icp possible)

Before the first mission run (README "Real rover: autonomy"):
  * measure camera_height / camera_pitch_deg and pass them: the localizer
    rejects every fix if the camera height is 0.12 m off the URDF's;
  * tags ONLY on the start zone's walls (organisers, 2026-12-21), tag_layout:=
    wall (default): ID 0 on the WEST wall 1.00 m down from the top-left corner,
    facing east; ID 1 on the NORTH wall 1.00 m right of the corner, facing
    south. Plate TOP 0.45 m above the floor (tag_top:=, measure it), 0.25 m
    plate (0.184 m black square), nothing on the back. ArUco DICT_4X4_50 by
    default; tag_family:=apriltag for tag36h11. Print them with
    scripts/gen_markers.py [--family apriltag] --ids 0 1, or the anchor is wrong
    by however far they are off;
  * put the rover near the MIDDLE of the start zone: it turns in place to find
    the tags and needs ~0.7 m clear of both walls;
  * wheels off the ground first: check forward is forward and a left turn is left
    (swap_sides / invert_left / invert_right), and that /estop stops them.
"""

import os
import sys
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource

CAM = '/camera/camera'      # realsense2_camera 4.5x, as rover_real.launch.py

# rover_real.launch.py arguments this file passes through unchanged
PASS = ('lidar_port', 'lidar_baud', 'mcu_port', 'swap_sides', 'invert_left', 'invert_right',
        'pwm_limit', 'max_wheel_speed', 'track_scale', 'lidar_yaw_deg', 'lidar_tilt_deg', 'camera_height',
        'camera_pitch_deg', 'lidar_height', 'odom_source', 'profile', 'database_path',
        'lidar_range_max', 'rviz', 'yolo', 'yolo_weights', 'yolo_rate', 'power_log', 'arm',
        'encoders', 'ignore_encoders', 'enc_auto_drop', 'ticks_per_rev', 'body', 'lidar', 'wall_mask', 'wall_margin',
        'rear_camera', 'rear_camera_info_url', 'rear_camera_x', 'rear_camera_y', 'rear_camera_height',
        'rear_camera_pitch_deg')


def lidar_mode(v):
    """lidar:= off | assist | full (false = off, true = full).
    off     no lidar at all: the camera does everything
    assist  the lidar runs but only as a BACKUP to the camera slip check, its points
            wall-masked; not in the map, not for odometry. Unplugged or stale: ignored
    full    the old setup: scan into RTAB-Map's grid, odom_source:=icp allowed, the
            slip check on the raw scan (walls included: not for the 2027 competition)"""
    m = {'false': 'off', 'true': 'full', 'no': 'off', 'none': 'off'}.get(v.strip().lower(), v.strip().lower())
    if m not in ('off', 'assist', 'full'):
        raise RuntimeError(f"lidar must be off, assist or full (or false / true), not {v!r}")
    return m


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    scripts = os.path.join(share, 'scripts')
    a = context.launch_configurations
    py = 'python3'
    # the berm and arena size given on the day, for every node that reads arena_layout
    os.environ['CAC_BERM'], os.environ['CAC_ARENA'] = a['berm'], a['arena']
    os.environ['CAC_TAG_TOP'] = a['tag_top']
    os.environ['CAC_TAG_LAYOUT'] = a['tag_layout']
    lidar = lidar_mode(a['lidar'])
    if lidar != 'full' and a['odom_source'] == 'icp':
        raise RuntimeError('odom_source:=icp needs lidar:=full (it matches the walls: not for the competition)')
    depth = '/masked/depth' if a['wall_mask'].lower() == 'true' else CAM + '/aligned_depth_to_color/image_raw'
    sys.path.insert(0, scripts)
    import arena_layout as A        # noqa: E402  (fails loudly on a bad berm:=)
    print(A.describe(), flush=True)
    # one folder per run: log, report, camera frames, energy CSV (run_logger.py, run_report.py)
    run_dir = os.path.expanduser(a['run_dir'] or time.strftime('~/cac_runs/real/%Y-%m-%d_%H%M%S'))
    record = a['record'].lower() == 'true'
    if record:
        os.makedirs(run_dir, exist_ok=True)
        print(f'run folder: {run_dir}  (afterwards: python3 scripts/run_report.py {run_dir})', flush=True)
    out = [
        SetEnvironmentVariable('CAC_BERM', a['berm']),
        SetEnvironmentVariable('CAC_ARENA', a['arena']),
        SetEnvironmentVariable('CAC_TAG_TOP', a['tag_top']),
        SetEnvironmentVariable('CAC_TAG_LAYOUT', a['tag_layout']),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'rover_real.launch.py')),
            launch_arguments={'model': 'cac_bot', 'mapping': 'rtabmap', 'nav': 'true',
                              'mcu_protocol': 'drive',
                              'power_out': os.path.join(run_dir, 'power.csv') if record else '',
                              **{k: a[k] for k in PASS}}.items()),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'marker_localizer.py'), '--ros-args',
                            '-p', f'image_topic:={CAM}/color/image_raw',
                            '-p', f'camera_info_topic:={CAM}/color/camera_info',
                            '-p', 'imu_topic:=/imu/data',
                            '-p', f'tag_family:={a["tag_family"]}',
                            # the rear webcam, if fitted: the tags behind the rover
                            '-p', 'extra_cameras:=' + ('/rear_cam/image_raw|/rear_cam/camera_info'
                                                       if a['rear_camera'] else ''),
                            '-p', f'uncalibrated_hfov_deg:={a["rear_camera_hfov_deg"]}'],
                       name='marker_localizer', output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'crater_detector.py')],
                       name='crater_detector', output='screen'),
        # stuck (wheels vs the camera; lidar:=assist adds the wall-masked lidar as a backup),
        # tilt (IMU), localisation
        # jumps -> /safety/status
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'safety_monitor.py'), '--ros-args',
                            '-p', 'imu_topic:=/imu/data',
                            '-p', f'motion_source:={ {"off": "camera", "assist": "auto", "full": "scan"}[lidar]}',
                            '-p', f'wall_margin:={a["wall_margin"]}',
                            '-p', f'rgb_topic:={CAM}/color/image_raw',
                            '-p', f'depth_topic:={depth}',
                            '-p', f'camera_info_topic:={CAM}/color/camera_info'],
                       name='safety_monitor', output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'arena_keepout.py')],
                       name='arena_keepout', output='screen'),
        # the line driven, map frame, for RViz on a laptop (/trail)
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'trail_publisher.py')],
                       name='trail_publisher', output='screen'),
    ]
    if record:
        out.append(ExecuteProcess(cmd=[py, os.path.join(scripts, 'run_logger.py'), '--ros-args',
                                       '-p', f'run_dir:={run_dir}',
                                       '-p', f'image_topic:={CAM}/color/image_raw',
                                       '-p', f'frame_every:={a["frame_every"]}'],
                                  name='run_logger', output='screen'))
    servo = a['arm'] == 'servo'
    if servo:
        # the arm's servo driver (bot_arm), real hardware: no robot_state_publisher of its
        # own (rover_real's publishes cac_bot arm:=servo; the driver's /joint_states moves it)
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('bot_arm'),
                                                       'launch', 'arm.launch.py')),
            launch_arguments={'sim': 'false', 'rsp': 'false', 'rviz': 'false', 'gui': a['arm_gui'],
                              'backend': a['arm_backend'], 'port': a['arm_port'],
                              'start_pose': a['arm_start_pose']}.items()))
    if a['mission'].lower() == 'true':
        cmd = [py, os.path.join(scripts, 'autonomous_mission.py'), '--real',
               '--cycles', a['cycles'], '--time-limit', a['time_limit']]
        if servo:
            cmd += ['--arm', 'servo', '--scoops', a['scoops'], '--curls', a['curls']]
        else:
            cmd += ['--drive-only', '--scoops', '1',
                    '--nose', a['nose'], '--body', a['body'], '--face-gap', a['face_gap'], '--berm-gap', a['berm_gap']]
        if a['pile']:
            cmd += ['--pile', a['pile']]
        out.append(TimerAction(period=float(a['mission_delay']), actions=[
            ExecuteProcess(cmd=cmd, name='autonomous_mission', output='screen')]))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg('lidar', default_value='assist',
            description='THE lidar switch. assist (default): RealSense map, wheel+gyro odometry, '
                        'camera slip check with the wall-masked lidar only as a backup (unplugged / '
                        'stale: ignored). off: no RPLidar at all. full: the old lidar setup '
                        '(odom_source:=icp possible; walls used: not for the competition)'),
        arg('wall_mask', default_value='true',
            description='all depth through depth_wall_mask.py: nothing on or past a wall is used'),
        arg('wall_margin', default_value='0.30',
            description='m inside the wall line also blanked; covers the tag anchor\'s error (0.15 let wall cells through in the sim)'),
        arg('tag_layout', default_value='wall',
            description='gen_competition.TAG_LAYOUTS: wall (0 west wall, 1 north wall), west, west2'),
        arg('lidar_port', default_value='/dev/rplidar'),
        arg('lidar_baud', default_value='256000', description='A2M12'),
        arg('mcu_port', default_value='/dev/rover_mcu'),
        arg('swap_sides', default_value='true', description='true with both inverts: the real wiring (turns checked 2026-12-22)'),
        arg('invert_left', default_value='true', description='rover drove backwards when told forwards (2026-12-21)'),
        arg('invert_right', default_value='true', description='rover drove backwards when told forwards (2026-12-21)'),
        arg('pwm_limit', default_value='80', description='max |pwm| of 255; keep it low at first'),
        arg('max_wheel_speed', default_value='0.419', description='wheel m/s at pwm 255: calibrate.py drive'),
        arg('track_scale', default_value='1.0', description='effective / wheel track: calibrate.py spin'),
        arg('encoders', default_value='true',
            description="use the v2 drive board's ENC lines for /odom (dead reckoning without them)"),
        arg('ignore_encoders', default_value='FL', description='FL encoder not read (2026-12-22); empty = all four'),
        arg('enc_auto_drop', default_value='true',
            description='drop a wheel encoder that keeps counting well under its same-side partner'),
        arg('ticks_per_rev', default_value='1440', description='encoder counts per wheel turn (x4)'),
        arg('lidar_tilt_deg', default_value='0', description='the real lidar is level'),
        arg('lidar_yaw_deg', default_value='0',
            description='180 if forward driving shows as backward ICP odometry'),
        arg('camera_height', default_value='', description='m above ground; MEASURE (empty = sim 0.60)'),
        arg('camera_pitch_deg', default_value='', description='deg down; MEASURE (empty = sim 15)'),
        arg('lidar_height', default_value='', description='m above ground; MEASURE (empty = sim 0.70)'),
        arg('rear_camera', default_value='',
            description='rear USB webcam, /dev/v4l/by-id/...-video-index0 (ls /dev/v4l/by-id); empty = none'),
        arg('rear_camera_info_url', default_value='',
            description='file:///home/<user>/rear_cam.yaml (camera_calibration, TESTING.md); empty = uncalibrated'),
        arg('rear_camera_hfov_deg', default_value='70',
            description='uncalibrated rear webcam only: its horizontal view, deg (spec sheet); calibrate instead'),
        arg('rear_camera_x', default_value='', description='rear webcam lens, base x m; MEASURE (empty = -0.204, back face)'),
        arg('rear_camera_y', default_value='', description='rear webcam lens, base y m, left + (empty = 0)'),
        arg('rear_camera_height', default_value='', description='m above ground; MEASURE (empty = 0.45)'),
        arg('rear_camera_pitch_deg', default_value='', description='deg down; MEASURE (empty = 5)'),
        arg('odom_source', default_value='wheel',
            description='wheel (encoders + gyro EKF), mixed (plus visual speed), visual, or icp (needs lidar:=full)'),
        arg('profile', default_value='jetson'),
        arg('database_path', default_value='~/.ros/real_rover.db',
            description='RTAB-Map DELETES this at start: never point it at a map you keep'),
        arg('lidar_range_max', default_value='0.0'),
        arg('rviz', default_value='false', description='run RViz on a laptop instead'),
        arg('yolo', default_value='false',
            description='cac_yolo detector: boulders/craters/markers into both Nav2 costmaps'),
        arg('yolo_weights', default_value='', description='empty = cac_yolo26n_v2.pt; on the Jetson export a .engine'),
        arg('yolo_rate', default_value='8', description='max YOLO frames/s'),
        arg('power_log', default_value='auto', description='energy log (tegrastats) on a Jetson'),
        arg('mission', default_value='false', description='true: autonomous_mission.py --real --drive-only'),
        arg('record', default_value='true', description='run_logger.py: log + camera frames for run_report.py'),
        arg('run_dir', default_value='', description='default ~/cac_runs/real/<date_time>'),
        arg('frame_every', default_value='1.0', description='s between saved camera frames, 0 = none'),
        arg('mission_delay', default_value='30.0', description='s; RTAB-Map and Nav2 up first'),
        arg('pile', default_value='', description='X,Y: skip the pile search (face x, lane y, arena m)'),
        arg('cycles', default_value='20',
            description='cap on dig-carry-dump cycles; 20 = as many as fit: a cycle starts only if '
                        'the mean measured cycle + 25 s fits before time_limit - 20 s. 1 for a first test'),
        arg('arm', default_value='false',
            description='false: no arm (the drive-only mission); servo: the 4-servo arm '
                        '(BOT_URDF), bot_arm drives it and the mission digs with it'),
        arg('arm_backend', default_value='',
            description='arm:=servo: none|serial|pca9685 (empty = bot_arm config/servos.yaml)'),
        arg('arm_port', default_value='', description='arm:=servo, backend serial: the servo ESP32 port'),
        arg('arm_start_pose', default_value='',
            description='arm:=servo: pose to move to at start (empty = servos limp until the first command)'),
        arg('arm_gui', default_value='false', description='arm:=servo: bot_arm slider panel (needs a display)'),
        arg('scoops', default_value='2', description='arm:=servo: scoops per cycle'),
        arg('curls', default_value='3', description='arm:=servo: dig-curl-dump repeats per dig stop'),
        arg('body', default_value='0.25,-0.33,0.30,-0.30',
            description="the robot's OUTER outline 'front,rear,left,right' m from base_footprint "
                        "(rear, right negative): Nav2's footprint and the mission's body checks"),
        arg('nose', default_value='0.24',
            description='m, base_footprint to the FRONT-most point of the chassis (tape-measure it '
                        'with the arm as it is now): every drive-only stop is placed by it'),
        arg('face_gap', default_value='0.30', description='m, nose to the pile face at the dig stop'),
        arg('berm_gap', default_value='0.10',
            description='m, nose short of the berm target\'s near (east) edge at the unload stop'),
        arg('tag_top', default_value='0.45',
            description='m, the MEASURED height of each tag plate\'s top above the arena floor (<= 0.60)'),
        arg('tag_family', default_value='aruco',
            description='aruco (DICT_4X4_50) or apriltag (tag36h11); print tags 0 and 1, see README'),
        arg('time_limit', default_value='600', description='s of run: 600 prelims, 900 the final'),
        arg('berm', default_value='1,4.25',
            description='X,Y m: berm target centre as CAC gives it, X right and Y DOWN from the '
                        'start zone top-left corner'),
        arg('arena', default_value='9,5', description='L,W m: the measured arena length and width'),
        OpaqueFunction(function=launch_setup),
    ])
