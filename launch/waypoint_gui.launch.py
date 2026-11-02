#!/usr/bin/env python3
"""
Waypoint GUI for the control laptop: RViz with the Nav2 panel on the rover's map,
and the rulebook zones drawn over it. Needs launch/nav.launch.py running (on
the rover, rover_real.launch.py mapping:=rtabmap nav:=true).

    ros2 launch cac_sim waypoint_gui.launch.py                       # sim
    ros2 launch cac_sim waypoint_gui.launch.py use_sim_time:=false start:='1.2 0.8 90'

start is the rover's start pose in ARENA coordinates (x y deg); the map frame
sits there, and the zone outlines are placed from it.

In RViz:
  ONE GOAL     "Nav2 Goal" in the toolbar, click a point on the map, drag the heading.
  WAYPOINTS    Nav2 panel -> "Waypoint / Nav Through Poses Mode", then "Nav2 Goal"
               once per waypoint (each is numbered on the map), then
               "Start Waypoint Following" (one goal after another, waypoint_follower)
               or "Start Nav Through Poses" (one plan through all of them).
  STOP         Nav2 panel -> "Cancel".

RULEBOOK: every goal sent from here is TELEROBOTIC operation, not autonomy.
It earns no autonomy points for that leg and cannot be used at all during a
hands-free attempt. Announce an autonomy failure before using it as a fallback.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    a = context.launch_configurations
    sim = a['use_sim_time'].lower() == 'true'
    overlay = ['python3', os.path.join(share, 'scripts', 'arena_overlay.py'), '--start', *a['start'].split()]
    if not sim:
        overlay.append('--real')
    return [
        ExecuteProcess(cmd=overlay, name='arena_overlay', output='screen'),
        Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
             arguments=['-d', os.path.join(share, 'config', 'nav_waypoints.rviz')],
             parameters=[{'use_sim_time': sim}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true', description='false on the real rover'),
        DeclareLaunchArgument('start', default_value='1.0 1.0 0',
                              description="rover start pose, arena 'x y deg'"),
        OpaqueFunction(function=launch_setup),
    ])
