#!/usr/bin/env python3
"""
The whole sim for the 4-servo arm robot (BOT_URDF, 2026-12-20):

    ros2 launch cac_sim servo_arm_sim.launch.py                 # GUI, demo runs
    ros2 launch cac_sim servo_arm_sim.launch.py demo:=false     # just the robot
    ros2 launch cac_sim servo_arm_sim.launch.py gui:=false cycles:=2

  * Gazebo, the competition arena, cac_bot with arm:=servo (sim.launch.py):
    drive on /cmd_vel, RealSense + RPLidar + IMU on the mast, front gate on
    /hopper/gate_cmd, four arm servos on /arm/<joint>/cmd
  * bot_arm's servo_driver with backend gazebo (+ its slider panel, arm_gui:=true):
    the same poses, ramp and collision checks as on the real robot, so
    `ros2 run bot_arm arm_cli.py pose dig` etc. work here
  * after demo_delay s, servo_dig_demo.py: a grain bed, then dig -> curl ->
    carry -> lift -> pour into the hopper, cycles times, then the gate opens.
    The pick-up is SCRIPTED (see that script's header); the rest is physics.

Spawns in the start zone (world -3.5, 1.5) facing east (+x), clear ground ahead.
Servo strength and arm masses are guesses until measured: servo_torque_kgcm
(default 60) and arm_mass_scale (CAD x 0.35).
"""
import os

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC


def generate_launch_description():
    sim_share = get_package_share_directory('cac_sim')
    arm_share = get_package_share_directory('bot_arm')
    demo_exe = os.path.join(get_package_prefix('cac_sim'), 'lib', 'cac_sim', 'servo_dig_demo.py')
    args = [
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('arm_gui', default_value='true', description='bot_arm slider panel'),
        DeclareLaunchArgument('demo', default_value='true'),
        DeclareLaunchArgument('demo_delay', default_value='25.0', description='s before the demo starts'),
        DeclareLaunchArgument('cycles', default_value='1'),
        DeclareLaunchArgument('x', default_value='-3.5'),
        DeclareLaunchArgument('y', default_value='1.5'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('servo_torque_kgcm', default_value='60'),
        DeclareLaunchArgument('arm_mass_scale', default_value='0.35'),
    ]
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(sim_share, 'launch', 'sim.launch.py')),
        launch_arguments={
            'model': 'cac_bot', 'arm': 'servo', 'world': 'competition', 'route_markers': 'false',
            'gui': LC('gui'), 'x': LC('x'), 'y': LC('y'), 'yaw': LC('yaw'),
            'servo_torque_kgcm': LC('servo_torque_kgcm'), 'arm_mass_scale': LC('arm_mass_scale'),
        }.items())
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(arm_share, 'launch', 'arm.launch.py')),
        launch_arguments={'sim': 'true', 'gui': LC('arm_gui')}.items())
    demo = TimerAction(period=LC('demo_delay'), actions=[ExecuteProcess(
        cmd=['python3', demo_exe, '--world', 'cac_arena', '--cycles', LC('cycles')],
        output='screen', condition=IfCondition(LC('demo')))])
    # the driver waits for Gazebo's /joint_states, so it can start with the sim
    return LaunchDescription(args + [sim, TimerAction(period=8.0, actions=[driver]), demo])
