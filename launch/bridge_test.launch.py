#!/usr/bin/env python3
"""
BENCH TEST, NO ROVER: rover_bridge.py against a simulated motor controller, the
same bridge and the same serial protocol rover_real.launch.py uses.

    ros2 launch cac_sim bridge_test.launch.py

    # second terminal, to drive (keyboard; i/j/l/, and k to stop):
    ros2 run teleop_twist_keyboard teleop_twist_keyboard

    # watch it
    ros2 topic echo /rover/status

    # the actual board on the desk instead of the simulated one. THE MOTORS WILL
    # TURN if they are wired up: wheels off the ground, or the drivers unpowered.
    # It speaks the team's ESP32 sketch (mcu_protocol:=drive, pwm capped at pwm_limit);
    # mcu_protocol:=cac for firmware/rover_base. The simulated board is always cac.
    ros2 launch cac_sim bridge_test.launch.py mcu_port:=/dev/rover_mcu

Starts
  scripts/fake_rover_base.py  the simulated board (not when mcu_port is set)
  rover_bridge.py             /cmd_vel -> serial, ticks -> /odom + TF odom -> base_footprint

`model` sets the wheel radius and track, as in rover_real.launch.py. The
simulated wheels never slip, so /odom here is exact; that says the link and the
arithmetic work, nothing about odometry on the real ground.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node

FAKE_PORT = '/tmp/fake_rover_base'

# Wheel radius and track, m, per urdf/<model>.urdf.xacro (rover_real.launch.py DRIVE)
DRIVE = {
    'rover': (0.16, 0.74),
    'cac_bot': (0.0845, 0.4264),
}


def launch_setup(context):
    a = context.launch_configurations      # all plain strings by now
    model = a['model']
    if model not in DRIVE:
        raise RuntimeError(f'model:={model}: expected one of {sorted(DRIVE)}')
    wheel_r, track = DRIVE[model]
    out = []
    if not a['mcu_port']:
        script = os.path.join(get_package_share_directory('cac_sim'), 'scripts', 'fake_rover_base.py')
        out.append(ExecuteProcess(cmd=['python3', script, '--link', FAKE_PORT, '--wheel-radius', str(wheel_r)],
                                  name='fake_rover_base', output='screen'))
    out.append(Node(package='cac_sim', executable='rover_bridge.py', name='rover_bridge', output='screen',
                    parameters=[{'port': a['mcu_port'] or FAKE_PORT,
                                 'protocol': a['mcu_protocol'] if a['mcu_port'] else 'cac',
                                 'encoders': not a['mcu_port'] or a['mcu_protocol'] == 'cac',
                                 'pwm_limit': int(a['pwm_limit']),
                                 'wheel_radius': wheel_r,
                                 'track': track}]))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg('model', default_value='cac_bot', description="wheel geometry: 'rover' or 'cac_bot'"),
        arg('mcu_port', default_value='', description='empty = the simulated board; else the real one'),
        arg('mcu_protocol', default_value='drive', description="real board: drive (team sketch) or cac"),
        arg('pwm_limit', default_value='80', description='mcu_protocol:=drive: max |pwm| sent, of 255'),
        OpaqueFunction(function=launch_setup),
    ])
