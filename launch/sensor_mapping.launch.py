#!/usr/bin/env python3
"""
BENCH TEST, NO ROVER: RPLidar + RealSense mapping together on a hand-held or
cart rig. No motor controller, URDF, wheel odometry or EKF; for the rover itself
use rover_real.launch.py mapping:=rtabmap.

    # rig carried by hand: visual odometry, full 6 DoF
    ros2 launch cac_sim sensor_mapping.launch.py rviz:=true

    # rig on a cart with the lidar level: lidar ICP odometry, usually steadier indoors
    ros2 launch cac_sim sensor_mapping.launch.py odom_source:=icp rviz:=true

    # sensors only, to look at them before mapping
    ros2 launch cac_sim sensor_mapping.launch.py mapping:=false rviz:=true

    # 2D slam_toolbox instead of RTAB-Map (what rover_real.launch.py runs by
    # default): level lidar, ICP odometry; the camera is only shown, not mapped
    ros2 launch cac_sim sensor_mapping.launch.py mapping:=slam_toolbox rviz:=true

    # RealSense alone, no lidar plugged in: depth-only grid, visual odometry
    ros2 launch cac_sim sensor_mapping.launch.py lidar:=false rviz:=true

    # RPLidar alone, no camera: scan matching only. Keep the lidar LEVEL; Boost
    # gives scan matching three times the points
    ros2 launch cac_sim sensor_mapping.launch.py camera:=false lidar_scan_mode:=Boost rviz:=true

    # save the 2D map when done (RTAB-Map also keeps database_path):
    ros2 run nav2_map_server map_saver_cli -f ~/test_map

Starts
  rplidar_ros                 /scan in frame lidar_link
  realsense2_camera           640x480 @ 15 Hz colour + depth aligned to colour, no IMU
                              (visual odometry does not use it, and a D435 has none)
  static_transform_publisher  camera_link -> lidar_link, from lidar_tf
  mapping:=true               rgbd_odometry or icp_odometry, then rtabmap: /map + TF map -> odom
  mapping:=slam_toolbox       icp_odometry, then slam_toolbox (config/slam_toolbox_rover.yaml,
                              base frame camera_link): /map + TF map -> odom
  rviz:=true                  rviz2, config/sensor_mapping.rviz

THE RIG. camera_link is the root of the rig (x forward, y left, z up), so there
is one thing to measure: where the lidar sits relative to the camera, given as
lidar_tf:='x y z yaw pitch roll', in m and rad. Check it before trusting a map:
put something in front of the rig. If it shows up BEHIND in RViz, the lidar is
turned the other way round on the rig; add 3.14159 to yaw.

ODOMETRY. A map is only as good as this, and neither source has a backup here:
  visual  needs texture in view; bare walls or a fast turn lose tracking
  icp     needs a LEVEL lidar (it forces planar motion) and walls or furniture
          around it; a tilted lidar gives it one line of floor to match

lidar_baud: 115200 for A1 / A2M8, 256000 for A2M12 / A3, 1000000 for S2 -- check
the label.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

CAM = '/camera/camera'    # realsense2_camera 4.5x: camera_namespace/camera_name

COMMON = {
    'frame_id': 'camera_link',
    'subscribe_depth': True,
    'subscribe_rgb': True,
    'approx_sync': True,
    # the lidar runs at 10 Hz against the camera's 15, so a matching scan can be
    # up to 50 ms away (the same reasoning as rtabmap.launch.py)
    'approx_sync_max_interval': 0.05,
    'qos_image': 2,
    'qos_camera_info': 2,
}

# Not rtabmap.launch.py's RTABMAP_PARAMS: those are for the rover on sand. Its
# Grid/Footprint* box alone would erase everything within 0.9 m of this rig.
SLAM_PARAMS = {
    'Reg/Strategy': '0',              # visual links; a level scan refines nothing it needs here
    'Vis/MinInliers': '20',
    'RGBD/AngularUpdate': '0.05',
    'RGBD/LinearUpdate': '0.05',
    'Rtabmap/DetectionRate': '2.0',
    'Mem/IncrementalMemory': 'true',
    # Grid from both sensors, ground split by normals: the rig's height changes in the hand.
    'Grid/Sensor': '2',
    'Grid/3D': 'false',
    'Grid/CellSize': '0.05',
    'Grid/RangeMax': '6.0',
    'Grid/NormalsSegmentation': 'true',
    'Grid/RayTracing': 'true',
}

# camera:=false. No images means no visual loop closure, so loops are found by
# position alone (RGBD/ProximityBySpace) and only close if drift stays within reach.
LIDAR_ONLY_PARAMS = {
    'subscribe_depth': False,
    'subscribe_rgb': False,
    'Reg/Strategy': '1',              # ICP links
    'RGBD/NeighborLinkRefining': 'true',
    'RGBD/ProximityBySpace': 'true',
    'RGBD/ProximityPathMaxNeighbors': '10',
    'Icp/VoxelSize': '0.05',
    'Icp/PointToPlane': 'false',
    'Icp/MaxCorrespondenceDistance': '0.3',
    'Mem/NotLinkedNodesKept': 'false',
    'Grid/Sensor': '0',
    'Grid/NormalsSegmentation': 'false',
    'Grid/RangeMax': '12.0',
}

VIS_ODOM_PARAMS = {
    'Odom/Strategy': '0',             # frame-to-map
    'Odom/ResetCountdown': '1',       # recover rather than sit dead
    'Vis/MinInliers': '10',
}

ICP_ODOM_PARAMS = {
    'Odom/Strategy': '0',
    'Odom/ScanKeyFrameThr': '0.6',
    'Odom/ResetCountdown': '1',
    'Icp/VoxelSize': '0.05',
    'Icp/PointToPlane': 'false',      # one plane has no useful normals
    'Icp/MaxCorrespondenceDistance': '0.3',
    'Icp/Iterations': '30',
    'Icp/Epsilon': '0.001',
    'Reg/Force3DoF': 'true',
}


def large_images():
    # whole camera frames over shared memory; the file says why
    return SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                                  os.path.join(get_package_share_directory('cac_sim'), 'config',
                                               'fastdds_large_images.xml'))


def include(path, args):
    # forwarding=False: the included launch sees only `args`, not this file's
    # arguments (rs_launch.py warns about every one it does not know). It does not
    # see this file's environment either, so large_images() again: without it the
    # camera stays on the default transport and odometry runs at ~2 Hz.
    return GroupAction([large_images(),
                        IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                                 launch_arguments=args.items())],
                       scoped=True, forwarding=False)


def slam_toolbox(params):
    """slam_toolbox online async, started so it actually maps on either ROS distro.

    Humble (JetPack 6): a plain node that starts mapping on its own. Jazzy (JetPack 7, the sim) and
    later: a lifecycle node. Started as a plain Node there it sits 'unconfigured'
    for good (no /map, no map->odom, no error), so configure and then activate it,
    as slam_toolbox's own launch files do. Measured 2026-11-08 on the laptop.
    """
    kw = dict(package='slam_toolbox', executable='async_slam_toolbox_node', name='slam_toolbox',
              namespace='', output='screen')
    if os.environ.get('ROS_DISTRO', 'humble') == 'humble':
        return [Node(parameters=params, **kw)]
    node = LifecycleNode(parameters=params + [{'use_lifecycle_manager': False}], **kw)
    change = lambda t: EmitEvent(event=ChangeState(  # noqa: E731
        lifecycle_node_matcher=matches_action(node), transition_id=t))
    return [node, change(Transition.TRANSITION_CONFIGURE),
            RegisterEventHandler(OnStateTransition(
                target_lifecycle_node=node, start_state='configuring', goal_state='inactive',
                entities=[change(Transition.TRANSITION_ACTIVATE)]))]


def launch_setup(context):
    a = context.launch_configurations      # all plain strings by now
    on = lambda k: a[k].lower() == 'true'  # noqa: E731
    mapping = {'true': 'rtabmap', 'false': 'none'}.get(a['mapping'].lower(), a['mapping'].lower())
    if mapping not in ('rtabmap', 'slam_toolbox', 'none'):
        raise RuntimeError(f"mapping must be true (rtabmap), slam_toolbox or false, not '{a['mapping']}'")
    if mapping == 'slam_toolbox' and not on('lidar'):
        raise RuntimeError('mapping:=slam_toolbox needs the lidar')
    # no images, so nothing else could drive it; slam_toolbox matches scans, so
    # its odometry is the lidar's too
    odom_source = 'icp' if not on('camera') or mapping == 'slam_toolbox' else a['odom_source']
    if odom_source not in ('visual', 'icp'):
        raise RuntimeError(f"odom_source must be visual or icp, not '{odom_source}'")
    if odom_source == 'icp' and not on('lidar'):
        raise RuntimeError('odom_source:=icp needs the lidar; use lidar:=true or odom_source:=visual')
    if not on('camera') and not on('lidar'):
        raise RuntimeError('camera:=false and lidar:=false leaves no sensor')
    lidar_tf = a['lidar_tf'].split()
    if len(lidar_tf) != 6:
        raise RuntimeError(f"lidar_tf must be 'x y z yaw pitch roll', not '{a['lidar_tf']}'")

    out = []
    if on('camera'):
        out.append(include(os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py'), {
            'rgb_camera.color_profile': '640,480,15',
            'depth_module.depth_profile': '640,480,15',
            'align_depth.enable': 'true',
            'enable_sync': 'true',          # colour and depth from the same instant
            'enable_gyro': 'false',
            'enable_accel': 'false',
            'pointcloud.enable': 'false',   # RTAB-Map makes its own; saves CPU
            'enable_infra1': 'false',
            'enable_infra2': 'false',
        }))

    out.append(Node(package='tf2_ros', executable='static_transform_publisher', name='lidar_on_rig', output='log',
                    arguments=[*sum(zip(('--x', '--y', '--z', '--yaw', '--pitch', '--roll'), lidar_tf), ()),
                               '--frame-id', 'camera_link', '--child-frame-id', 'lidar_link']))

    if on('lidar'):
        out.append(Node(package='rplidar_ros', executable='rplidar_composition', name='rplidar', output='screen',
                        parameters=[{'serial_port': a['lidar_port'],
                                     'serial_baudrate': int(a['lidar_baud']),
                                     'frame_id': 'lidar_link',
                                     # Only in Standard (360 points, fixed length). rplidar_ros 2.1.0 on an A2M12
                                     # aborts with heap corruption if it compensates a denser mode (Sensitivity 4
                                     # of 4 starts, Boost 4 of 6). Boost uncompensated: ~1180 points, stable, but
                                     # the length changes every scan, which slam_toolbox may not accept.
                                     'angle_compensate': a['lidar_scan_mode'] == 'Standard',
                                     'scan_mode': a['lidar_scan_mode'],
                                     'inverted': False}]))

    if mapping == 'slam_toolbox':
        # icp_odometry publishes odom -> camera_link; slam_toolbox adds map -> odom
        out.append(Node(package='rtabmap_odom', executable='icp_odometry', name='icp_odometry',
                        output='screen',
                        parameters=[{'frame_id': 'camera_link', 'odom_frame_id': 'odom',
                                     'qos_scan': 2, 'subscribe_scan': True, **ICP_ODOM_PARAMS}],
                        remappings=[('scan', '/scan'), ('odom', '/odom_icp')]))
        share = get_package_share_directory('cac_sim')
        out += slam_toolbox([os.path.join(share, 'config', 'slam_toolbox_rover.yaml'),
                             {'base_frame': 'camera_link'}])   # the rig has no base_footprint

    if mapping == 'rtabmap':
        common = {**COMMON, 'odom_frame_id': 'odom'}
        image_remaps = [('rgb/image', CAM + '/color/image_raw'),
                        ('depth/image', CAM + '/aligned_depth_to_color/image_raw'),
                        ('rgb/camera_info', CAM + '/color/camera_info')]
        odom_topic = {'visual': '/odom_visual', 'icp': '/odom_icp'}[odom_source]
        slam_params = {**common, **SLAM_PARAMS, 'subscribe_scan': on('lidar'),
                       'Grid/Sensor': '2' if on('lidar') else '1',   # 1 = depth camera only
                       'database_path': os.path.expanduser(a['database_path']),
                       'Reg/Force3DoF': 'true' if odom_source == 'icp' else 'false'}
        if not on('camera'):
            slam_params.update(LIDAR_ONLY_PARAMS)

        if odom_source == 'visual':
            out.append(Node(package='rtabmap_odom', executable='rgbd_odometry', name='rgbd_odometry',
                            output='screen', parameters=[{**common, **VIS_ODOM_PARAMS}],
                            remappings=image_remaps + [('odom', odom_topic)]))
        else:
            out.append(Node(package='rtabmap_odom', executable='icp_odometry', name='icp_odometry',
                            output='screen',
                            parameters=[{'frame_id': 'camera_link', 'odom_frame_id': 'odom',
                                         'qos_scan': 2, 'subscribe_scan': True, **ICP_ODOM_PARAMS}],
                            remappings=[('scan', '/scan'), ('odom', odom_topic)]))

        remaps = (image_remaps if on('camera') else []) + [('odom', odom_topic)]
        if on('lidar'):
            remaps.append(('scan', '/scan'))
        out.append(Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', output='screen',
                        parameters=[slam_params], remappings=remaps,
                        arguments=['-d']))   # delete the previous database on start

    if on('rviz'):
        share = get_package_share_directory('cac_sim')
        out.append(Node(package='rviz2', executable='rviz2', output='screen',
                        arguments=['-d', os.path.join(share, 'config', 'sensor_mapping.rviz')]))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        large_images(),
        arg('camera', default_value='true', description='false: RPLidar alone, always icp odometry'),
        arg('lidar', default_value='true', description='false: RealSense alone, no RPLidar plugged in'),
        arg('lidar_port', default_value='/dev/ttyUSB0'),
        arg('lidar_baud', default_value='256000', description='A2M12; see above for others'),
        arg('lidar_scan_mode', default_value='Standard', description='Standard, Boost or Sensitivity'),
        arg('lidar_tf', default_value='0 0 0.10 0 0 0',
            description="lidar relative to camera_link: 'x y z yaw pitch roll', m and rad"),
        arg('mapping', default_value='true',
            description='true = RTAB-Map, slam_toolbox = 2D slam_toolbox, false = the sensors and TF only'),
        arg('odom_source', default_value='visual', description="'visual' or 'icp' (level lidar)"),
        arg('database_path', default_value='~/.ros/sensor_mapping.db',
            description='wiped at each start; separate from the rover map in ~/.ros/rtabmap.db'),
        arg('rviz', default_value='false'),
        OpaqueFunction(function=launch_setup),
    ])
