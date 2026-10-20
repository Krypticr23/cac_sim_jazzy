#!/usr/bin/env python3
"""
ArUco detection plus the A -> B -> C marker route.

    ros2 launch cac_sim sim.launch.py            # terminal 1
    ros2 launch cac_sim marker_nav.launch.py     # terminal 2

Brings up two nodes:

    aruco_detector   /rgbd/image -> /aruco/markers, plus /aruco/debug_image
    marker_mission   /aruco/markers -> /cmd_vel, visiting each ID in turn

Both take their route and marker geometry from config/route.yaml, which is the
same file scripts/gen_route_markers.py used to place the marker stands. Do not
override marker_length or standoff here without regenerating the model.

Useful arguments:
    mission:=false      detector only, drive it yourself with teleop
    debug_image:=false  skip the annotated image, a little cheaper
    route_ids:="[0]"    servo on a different tag, e.g. one of the wall markers

This does not start the sim and does not start RTAB-Map. It is deliberately
independent of the SLAM stack: the mission needs bearing to a tag and nothing
else, so it runs whether or not mapping is up, which makes it useful for
isolating mobility problems from mapping ones.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('cac_sim')
    route_config = os.path.join(pkg_share, 'config', 'route.yaml')

    mission = LaunchConfiguration('mission')
    debug_image = LaunchConfiguration('debug_image')
    image_topic = LaunchConfiguration('image_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')

    detector = Node(
        package='cac_sim',
        executable='aruco_detector.py',
        name='aruco_detector',
        output='screen',
        parameters=[
            route_config,
            {
                'use_sim_time': True,
                'image_topic': image_topic,
                'camera_info_topic': camera_info_topic,
                'debug_image': debug_image,
            },
        ],
    )

    mission_node = Node(
        package='cac_sim',
        executable='marker_mission.py',
        name='marker_mission',
        output='screen',
        parameters=[route_config, {'use_sim_time': True}],
        condition=IfCondition(mission),
    )

    return LaunchDescription([
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('debug_image', default_value='true'),
        DeclareLaunchArgument('image_topic', default_value='/rgbd/image'),
        DeclareLaunchArgument('camera_info_topic', default_value='/rgbd/camera_info'),
        detector,
        mission_node,
    ])
