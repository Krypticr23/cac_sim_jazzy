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
  rover_real.launch.py   RPLidar, rover_bridge.py (/cmd_vel -> ESP32 DRIVE, /odom),
                         RealSense (colour, aligned depth, IMU -> madgwick -> /imu/data),
                         robot_state_publisher (cac_bot + the measured mounts),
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

Defaults are the 2026-11-29 bring-up's: LEVEL lidar (lidar_tilt_deg 0, depth +
scan grid), ICP odometry (no encoders on the team sketch, so wheel odometry is
dead reckoning), swap_sides true (the real wiring), profile jetson.

Before the first mission run (README "Real rover: autonomy"):
  * measure camera_height / camera_pitch_deg / lidar_height and pass them: the
    localizer rejects every fix if the camera height is 0.12 m off the URDF's;
  * TWO tags, IDs 0 and 1, at gen_competition.MARKERS: 0 on the start zone's west
    wall (0.04, 4.00) facing east, 1 on its south edge (1.00, 3.05) facing north,
    plate TOP 0.45 m above the floor (tag_top:=, measure it), 0.25 m plate (0.184 m black square). ArUco DICT_4X4_50 by
    default; tag_family:=apriltag for tag36h11. Print them with
    scripts/gen_markers.py [--family apriltag] --ids 0 1, or the anchor is wrong
    by however far they are off;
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
        'encoders', 'ticks_per_rev')


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    scripts = os.path.join(share, 'scripts')
    a = context.launch_configurations
    py = 'python3'
    # the berm and arena size given on the day, for every node that reads arena_layout
    os.environ['CAC_BERM'], os.environ['CAC_ARENA'] = a['berm'], a['arena']
    os.environ['CAC_TAG_TOP'] = a['tag_top']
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
                            '-p', f'tag_family:={a["tag_family"]}'],
                       name='marker_localizer', output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'crater_detector.py')],
                       name='crater_detector', output='screen'),
        # stuck (wheels vs lidar), tilt (IMU), localisation jumps -> /safety/status
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'safety_monitor.py'), '--ros-args',
                            '-p', 'imu_topic:=/imu/data'],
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
                    '--nose', a['nose'], '--face-gap', a['face_gap'], '--berm-gap', a['berm_gap']]
        if a['pile']:
            cmd += ['--pile', a['pile']]
        out.append(TimerAction(period=float(a['mission_delay']), actions=[
            ExecuteProcess(cmd=cmd, name='autonomous_mission', output='screen')]))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg('lidar_port', default_value='/dev/rplidar'),
        arg('lidar_baud', default_value='256000', description='A2M12'),
        arg('mcu_port', default_value='/dev/rover_mcu'),
        arg('swap_sides', default_value='true', description='the real wiring (2026-11-29)'),
        arg('invert_left', default_value='false'),
        arg('invert_right', default_value='false'),
        arg('pwm_limit', default_value='80', description='max |pwm| of 255; keep it low at first'),
        arg('max_wheel_speed', default_value='0.419', description='wheel m/s at pwm 255: calibrate.py drive'),
        arg('track_scale', default_value='1.0', description='effective / wheel track: calibrate.py spin'),
        arg('encoders', default_value='true',
            description="use the v2 drive board's ENC lines for /odom (dead reckoning without them)"),
        arg('ticks_per_rev', default_value='1440', description='encoder counts per wheel turn (x4)'),
        arg('lidar_tilt_deg', default_value='0', description='the real lidar is level'),
        arg('lidar_yaw_deg', default_value='0',
            description='180 if forward driving shows as backward ICP odometry'),
        arg('camera_height', default_value='', description='m above ground; MEASURE (empty = sim 0.60)'),
        arg('camera_pitch_deg', default_value='', description='deg down; MEASURE (empty = sim 15)'),
        arg('lidar_height', default_value='', description='m above ground; MEASURE (empty = sim 0.70)'),
        arg('odom_source', default_value='icp', description='icp, wheel or visual'),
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
        arg('cycles', default_value='1'),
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
        arg('time_limit', default_value='600'),
        arg('berm', default_value='1,4.25',
            description='X,Y m: berm target centre as CAC gives it, X right and Y DOWN from the '
                        'start zone top-left corner'),
        arg('arena', default_value='9,5', description='L,W m: the measured arena length and width'),
        OpaqueFunction(function=launch_setup),
    ])
