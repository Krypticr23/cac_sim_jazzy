#!/usr/bin/env python3
"""
REAL rover bring-up, basic: RPLidar + motor bridge + 2D SLAM. Drive it with
teleop and it maps as it goes.

    ros2 launch cac_sim rover_real.launch.py
    ros2 launch cac_sim rover_real.launch.py lidar_port:=/dev/ttyUSB0 mcu_port:=/dev/ttyACM0 \\
        lidar_baud:=115200 encoders:=true rviz:=true

    # second terminal, to drive (keyboard; i/j/l/, and k to stop):
    ros2 run teleop_twist_keyboard teleop_twist_keyboard

    # save the map when done:
    ros2 run nav2_map_server map_saver_cli -f ~/arena_map

Starts
  rplidar_ros          the lidar driver, /scan in frame lidar_link
  rover_bridge.py      /cmd_vel -> motor controller over serial, /odom + TF odom->base_footprint
  robot_state_publisher  the rover's frames from urdf/rover.urdf.xacro (lidar_tilt_deg:=0)
  slam_toolbox         online async 2D mapping: /map + TF map->odom (config/slam_toolbox_rover.yaml)
  rviz2                optional (rviz:=true), config/rover_real.rviz

The lidar MUST be mounted level for this: slam_toolbox is 2D. The tilted
17 deg mount from the sim is a terrain profiler for the RTAB-Map setup, not
for 2D SLAM. lidar_baud: 115200 for A1 / A2M8, 256000 for A2M12 / A3,
1000000 for S2 -- check the label on your unit.

Remember the wall rule: the arena walls must not be used for mapping or
navigation at the competition. A level 2D scan sees mostly walls, so this map is
for bring-up and testing; see README.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('cac_sim')
    xacro_path = os.path.join(share, 'urdf', 'rover.urdf.xacro')
    lc = LaunchConfiguration
    description = ParameterValue(
        Command(['xacro ', xacro_path, ' lidar_tilt_deg:=', lc('lidar_tilt_deg')]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('lidar_baud', default_value='115200'),
        DeclareLaunchArgument('mcu_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('encoders', default_value='true',
                              description='false: odometry dead-reckoned from commands'),
        DeclareLaunchArgument('lidar_tilt_deg', default_value='0'),
        DeclareLaunchArgument('slam', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),

        Node(package='rplidar_ros', executable='rplidar_composition', name='rplidar', output='screen',
             parameters=[{'serial_port': lc('lidar_port'),
                          'serial_baudrate': ParameterValue(lc('lidar_baud'), value_type=int),
                          'frame_id': 'lidar_link',
                          'angle_compensate': True,
                          'inverted': False}]),

        Node(package='cac_sim', executable='rover_bridge.py', name='rover_bridge', output='screen',
             parameters=[{'port': lc('mcu_port'),
                          'encoders': ParameterValue(lc('encoders'), value_type=bool)}]),

        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description}]),

        Node(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
             output='screen', condition=IfCondition(lc('slam')),
             parameters=[os.path.join(share, 'config', 'slam_toolbox_rover.yaml')]),

        Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(lc('rviz')),
             arguments=['-d', os.path.join(share, 'config', 'rover_real.rviz')]),
    ])
