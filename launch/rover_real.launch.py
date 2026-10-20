#!/usr/bin/env python3
"""
REAL rover bring-up: RPLidar + motor bridge + mapping, optionally RealSense,
RTAB-Map and YOLO. Written for a Jetson Orin Nano (see README, "Jetson Orin
Nano"); runs the same on a laptop.

    # basic: level lidar, 2D slam_toolbox map, drive with teleop
    ros2 launch cac_sim rover_real.launch.py
    ros2 launch cac_sim rover_real.launch.py lidar_port:=/dev/ttyUSB0 mcu_port:=/dev/ttyACM0 \\
        lidar_baud:=115200 encoders:=true rviz:=true

    # the competition setup, the one the sim runs: RealSense + 17 deg tilted
    # lidar into RTAB-Map, wheel+gyro EKF, YOLO backup, Jetson-sized settings
    ros2 launch cac_sim rover_real.launch.py mapping:=rtabmap yolo:=true \\
        yolo_weights:=$HOME/cac_ws/yolo_models/best.engine

    # second terminal, to drive (keyboard; i/j/l/, and k to stop):
    ros2 run teleop_twist_keyboard teleop_twist_keyboard

    # save the map when done (slam_toolbox; RTAB-Map keeps ~/.ros/rtabmap.db):
    ros2 run nav2_map_server map_saver_cli -f ~/arena_map

Starts
  rplidar_ros            the lidar driver, /scan in frame lidar_link
  rover_bridge.py        /cmd_vel -> motor controller over serial, /odom (+ TF odom->base_footprint
                         with slam_toolbox; with rtabmap the EKF publishes that TF)
  robot_state_publisher  the rover's frames from urdf/rover.urdf.xacro
  mapping:=slam_toolbox  online async 2D mapping: /map + TF map->odom (config/slam_toolbox_rover.yaml)
  mapping:=rtabmap       launch/rtabmap.launch.py with use_sim_time false, the RealSense
                         topics, lidar_input scan and profile (default jetson)
  realsense:=true        realsense2_camera, 640x480 @ 15 Hz colour + aligned depth + IMU
                         (default: true with rtabmap, false with slam_toolbox)
  yolo:=true             scripts/yolo_obstacles.py --real, in yolo_python (a venv)
  rviz:=true             rviz2, config/rover_real.rviz (leave it off on the Jetson itself;
                         run it on a laptop on the same ROS_DOMAIN_ID)

LIDAR MOUNT. lidar_tilt_deg must match the real mount: slam_toolbox is 2D and
needs a LEVEL scan (default 0 there); the RTAB-Map setup expects the sim's
mast-top mount pitched 17 deg down (default 17 there). lidar_baud: 115200 for
A1 / A2M8, 256000 for A2M12 / A3, 1000000 for S2 -- check the label.

Remember the wall rule: the arena walls must not be used for mapping or
navigation at the competition. A level 2D scan sees mostly walls, so the
slam_toolbox map is for bring-up and testing; set lidar_range_max for
RTAB-Map once it is agreed with the judges. See README.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

CAM = '/camera/camera'    # realsense2_camera 4.5x: camera_namespace/camera_name


def include(path, args):
    # forwarding=False: the included launch sees only `args`, not this file's
    # arguments (rs_launch.py warns about every one it does not know)
    return GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                                 launch_arguments=args.items())],
                       scoped=True, forwarding=False)


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    a = context.launch_configurations      # all plain strings by now
    on = lambda k: a[k].lower() == 'true'  # noqa: E731
    mapping = a['mapping']
    if mapping not in ('slam_toolbox', 'rtabmap', 'none'):
        raise RuntimeError(f"mapping must be slam_toolbox, rtabmap or none, not '{mapping}'")
    tilt = a['lidar_tilt_deg'] or ('17' if mapping == 'rtabmap' else '0')
    realsense = on('realsense') if a['realsense'] else mapping == 'rtabmap'
    if mapping == 'rtabmap' and not realsense:
        raise RuntimeError('mapping:=rtabmap needs the RealSense (images, depth and the gyro)')
    if on('yolo') and not realsense:
        raise RuntimeError('yolo:=true needs the RealSense')

    import xacro
    description = xacro.process_file(os.path.join(share, 'urdf', 'rover.urdf.xacro'),
                                     mappings={'lidar_tilt_deg': tilt}).toxml()
    out = [
        Node(package='rplidar_ros', executable='rplidar_composition', name='rplidar', output='screen',
             parameters=[{'serial_port': a['lidar_port'],
                          'serial_baudrate': int(a['lidar_baud']),
                          'frame_id': 'lidar_link',
                          'angle_compensate': True,
                          'inverted': False}]),

        Node(package='cac_sim', executable='rover_bridge.py', name='rover_bridge', output='screen',
             parameters=[{'port': a['mcu_port'],
                          'encoders': on('encoders'),
                          # with rtabmap the EKF owns odom->base_footprint
                          'publish_tf': mapping != 'rtabmap'}]),

        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description}]),
    ]

    if realsense:
        out.append(include(
            os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py'), {
                # 640x480 @ 15: what the sim camera is, and what the Orin Nano can
                # carry next to RTAB-Map and YOLO. Profile names: realsense2_camera 4.54+.
                'rgb_camera.color_profile': '640,480,15',
                'depth_module.depth_profile': '640,480,15',
                'align_depth.enable': 'true',       # YOLO boxes are in colour pixels
                'enable_gyro': 'true',
                'enable_accel': 'true',
                'unite_imu_method': '2',            # one /imu topic, accel interpolated
                'pointcloud.enable': 'false',       # RTAB-Map makes its own; saves CPU
                'enable_infra1': 'false',
                'enable_infra2': 'false',
            }))

    if mapping == 'slam_toolbox':
        out.append(Node(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
                        output='screen',
                        parameters=[os.path.join(share, 'config', 'slam_toolbox_rover.yaml')]))
    elif mapping == 'rtabmap':
        out.append(include(os.path.join(share, 'launch', 'rtabmap.launch.py'), {
                'use_sim_time': 'false',
                'profile': a['profile'],
                'viz': 'false',
                'lidar': 'true',
                'lidar_input': 'scan',
                'lidar_range_max': a['lidar_range_max'],
                'database_path': a['database_path'],
                'rgb_topic': CAM + '/color/image_raw',
                'depth_topic': CAM + '/aligned_depth_to_color/image_raw',
                'camera_info_topic': CAM + '/color/camera_info',
                'imu_topic': CAM + '/imu',
                'wheel_odom_topic': '/odom',
                'scan_topic': '/scan',
            }))

    if on('yolo'):
        cmd = [os.path.expanduser(a['yolo_python']), os.path.join(share, 'scripts', 'yolo_obstacles.py'),
               '--real', '--weights', os.path.expanduser(a['yolo_weights']),
               '--conf', a['yolo_conf'], '--max-rate', a['yolo_rate']]
        out.append(ExecuteProcess(cmd=cmd, name='yolo_obstacles', output='screen'))

    if on('rviz'):
        out.append(Node(package='rviz2', executable='rviz2', output='screen',
                        arguments=['-d', os.path.join(share, 'config', 'rover_real.rviz')]))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg('lidar_port', default_value='/dev/ttyUSB0'),
        arg('lidar_baud', default_value='115200'),
        arg('mcu_port', default_value='/dev/ttyACM0'),
        arg('encoders', default_value='true', description='false: odometry dead-reckoned from commands'),
        arg('mapping', default_value='slam_toolbox', description='slam_toolbox, rtabmap or none'),
        arg('lidar_tilt_deg', default_value='',
            description='lidar pitch, deg down; empty = 0 for slam_toolbox, 17 for rtabmap'),
        arg('realsense', default_value='', description='empty = on with rtabmap, off otherwise'),
        arg('profile', default_value='jetson', description="RTAB-Map settings: 'jetson' or 'pc'"),
        arg('lidar_range_max', default_value='0.0', description='RTAB-Map lidar range cap, m; the wall rule'),
        arg('database_path', default_value='~/.ros/rtabmap.db'),
        arg('yolo', default_value='false'),
        arg('yolo_python', default_value='~/cac_ws/yolo_venv/bin/python',
            description='python with ultralytics (and ROS via --system-site-packages)'),
        arg('yolo_weights', default_value='~/cac_ws/yolo_models/best.engine',
            description='.engine (TensorRT, exported on the Jetson) or .pt'),
        arg('yolo_conf', default_value='0.35'),
        arg('yolo_rate', default_value='8', description='max YOLO frames/s'),
        arg('rviz', default_value='false'),
        OpaqueFunction(function=launch_setup),
    ])
