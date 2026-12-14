#!/usr/bin/env python3
"""
The sim's FULL-AUTONOMY stack on the REAL cac_bot (Jetson Orin Nano, Humble):
the same nodes autonomy.launch.py runs in Gazebo, on the real sensors and the
team's ESP32 drive link, on the wall clock.

    # 1. bring-up only: sensors, bridge, RTAB-Map, Nav2, localizer, craters
    #    (drive with teleop; watch /localization/status and /crater/status)
    ros2 launch cac_sim rover_autonomy.launch.py camera_height:=0.42 camera_pitch_deg:=0 \\
        lidar_height:=0.55

    # 2. the mission, wheels only (no arm on the link): anchor, Nav2 legs, pile finder
    ros2 launch cac_sim rover_autonomy.launch.py ... mission:=true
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
  autonomous_mission.py  mission:=true only; --real --drive-only (see its docstring)

Defaults are the 2026-11-29 bring-up's: LEVEL lidar (lidar_tilt_deg 0, depth +
scan grid), ICP odometry (no encoders on the team sketch, so wheel odometry is
dead reckoning), swap_sides true (the real wiring), profile jetson.

Before the first mission run (README "Real rover: autonomy"):
  * measure camera_height / camera_pitch_deg / lidar_height and pass them: the
    localizer rejects every fix if the camera height is 0.12 m off the URDF's;
  * TWO tags, IDs 0 and 1, at gen_competition.MARKERS: 0 on the start zone's west
    wall (0.04, 4.00) facing east, 1 on its south edge (1.00, 3.05) facing north,
    top 0.60 m up, 0.25 m plate (0.184 m black square). ArUco DICT_4X4_50 by
    default; tag_family:=apriltag for tag36h11. Print them with
    scripts/gen_markers.py [--family apriltag] --ids 0 1, or the anchor is wrong
    by however far they are off;
  * wheels off the ground first: check forward is forward and a left turn is left
    (swap_sides / invert_left / invert_right), and that /estop stops them.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource

CAM = '/camera/camera'      # realsense2_camera 4.5x, as rover_real.launch.py

# rover_real.launch.py arguments this file passes through unchanged
PASS = ('lidar_port', 'lidar_baud', 'mcu_port', 'swap_sides', 'invert_left', 'invert_right',
        'pwm_limit', 'max_wheel_speed', 'lidar_yaw_deg', 'lidar_tilt_deg', 'camera_height',
        'camera_pitch_deg', 'lidar_height', 'odom_source', 'profile', 'database_path',
        'lidar_range_max', 'rviz', 'yolo', 'power_log')


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    scripts = os.path.join(share, 'scripts')
    a = context.launch_configurations
    py = 'python3'
    out = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'rover_real.launch.py')),
            launch_arguments={'model': 'cac_bot', 'mapping': 'rtabmap', 'nav': 'true',
                              'encoders': 'false', 'mcu_protocol': 'drive',
                              **{k: a[k] for k in PASS}}.items()),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'marker_localizer.py'), '--ros-args',
                            '-p', f'image_topic:={CAM}/color/image_raw',
                            '-p', f'camera_info_topic:={CAM}/color/camera_info',
                            '-p', 'imu_topic:=/imu/data',
                            '-p', f'tag_family:={a["tag_family"]}'],
                       name='marker_localizer', output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'crater_detector.py')],
                       name='crater_detector', output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(scripts, 'arena_keepout.py')],
                       name='arena_keepout', output='screen'),
    ]
    if a['mission'].lower() == 'true':
        cmd = [py, os.path.join(scripts, 'autonomous_mission.py'), '--real', '--drive-only',
               '--cycles', a['cycles'], '--scoops', '1', '--time-limit', a['time_limit']]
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
        arg('max_wheel_speed', default_value='0.419', description='wheel m/s at pwm 255: measure it'),
        arg('lidar_tilt_deg', default_value='0', description='the real lidar is level'),
        arg('lidar_yaw_deg', default_value='0',
            description='180 if forward driving shows as backward ICP odometry'),
        arg('camera_height', default_value='', description='m above ground; MEASURE (empty = sim 0.80)'),
        arg('camera_pitch_deg', default_value='', description='deg down; MEASURE (empty = sim 20)'),
        arg('lidar_height', default_value='', description='m above ground; MEASURE (empty = sim 0.90)'),
        arg('odom_source', default_value='icp', description='icp, wheel or visual'),
        arg('profile', default_value='jetson'),
        arg('database_path', default_value='~/.ros/real_rover.db',
            description='RTAB-Map DELETES this at start: never point it at a map you keep'),
        arg('lidar_range_max', default_value='0.0'),
        arg('rviz', default_value='false', description='run RViz on a laptop instead'),
        arg('yolo', default_value='false'),
        arg('power_log', default_value='auto', description='energy log (tegrastats) on a Jetson'),
        arg('mission', default_value='false', description='true: autonomous_mission.py --real --drive-only'),
        arg('mission_delay', default_value='30.0', description='s; RTAB-Map and Nav2 up first'),
        arg('pile', default_value='', description='X,Y: skip the pile search (face x, lane y, arena m)'),
        arg('cycles', default_value='1'),
        arg('tag_family', default_value='aruco',
            description='aruco (DICT_4X4_50) or apriltag (tag36h11); print tags 0 and 1, see README'),
        arg('time_limit', default_value='600'),
        OpaqueFunction(function=launch_setup),
    ])
