#!/usr/bin/env python3
"""
Nav2 with a Spatio-Temporal Voxel Layer (STVL) local costmap, for the sim and the
real rover (Jetson Orin Nano). Needs RTAB-Map running (map -> odom and /map):
launch/rtabmap.launch.py in the sim, rover_real.launch.py mapping:=rtabmap on the rover.

    ros2 launch cac_sim nav.launch.py                          # sim
    ros2 launch cac_sim nav.launch.py use_sim_time:=false \\
        depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \\
        depth_info_topic:=/camera/camera/aligned_depth_to_color/camera_info   # real (rover_real nav:=true does this)

    # send a goal (map frame = where the rover started):
    ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \\
        "{pose: {header: {frame_id: map}, pose: {position: {x: 6.7, y: 2.5}, orientation: {z: -0.707, w: 0.707}}}}"

PIPELINE, all in ONE component container (intra-process, one process to schedule):

  depth image --point_cloud_xyz (decimate 4, 5 cm voxels)--> /nav/depth_cloud --+--> STVL clearing (frustum)
                                                                                  |
              --obstacles_detection (ground split by surface normals)--> /nav/obstacles --> STVL marking
  depth + colour --point_cloud_xyzrgb (decimate 4, <= 2.6 m)--> /nav/rgb_cloud --> crater_detector.py,
                                       (decimate 2) --> /nav/rgb_cloud_fine --> the mission's pile finder
  /yolo/obstacles (confirmed rocks, map frame) --> STVL marking + global obstacle layer
  /map (RTAB-Map grid: depth + tilted lidar) --> global costmap static layer
  Smac Hybrid-A* (Reeds-Shepp, r >= 0.6 m) -> Regulated Pure Pursuit (no rotate-to-heading)
      -> velocity_smoother -> /cmd_vel

The tilted lidar is NOT a local costmap source: its line meets the ground 2.9 m
ahead, outside the 4 x 4 m local window; it reaches the planner through /map.

profile:=jetson (default) runs the controller at 10 Hz, the local costmap at 5 Hz
and plans on 0.10 m cells; profile:=pc doubles the rates and plans at 0.05 m.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

LIFECYCLE = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator',
             'waypoint_follower', 'velocity_smoother']

# profile:=pc, as (path of keys under ros__parameters' parent, key, value)
PC_OVERRIDES = [
    (['controller_server'], 'controller_frequency', 20.0),
    (['local_costmap', 'local_costmap'], 'update_frequency', 10.0),
    (['planner_server'], 'GridBased', {'downsample_costmap': False}),
]

# model:=cac_bot (urdf/cac_bot.urdf.xacro), same form. Footprints are relative to
# pivot_link, which on cac_bot is 0.035 m ahead of base_footprint (measured
# 2026-10-23): body -0.205..+0.236, bucket stowed (lift -1.45) out to +0.47,
# wheels and mast to +-0.26. It pivots near its middle, so the Hybrid-A* turning
# radius comes down; turn-in-place stays OFF in the controller all the same.
CAC_BOT_FOOTPRINT = "[[0.44, 0.26], [0.44, -0.26], [-0.24, -0.26], [-0.24, 0.26]]"
CAC_BOT_SERVO_FOOTPRINT = "[[0.44, 0.27], [0.44, -0.28], [-0.24, -0.28], [-0.24, 0.27]]"
MODEL_OVERRIDES = {
    'rover': [],
    'cac_bot': [
        (['local_costmap', 'local_costmap'], 'footprint', CAC_BOT_FOOTPRINT),
        (['global_costmap', 'global_costmap'], 'footprint', CAC_BOT_FOOTPRINT),
        (['planner_server'], 'GridBased', {'minimum_turning_radius': 0.40}),
    ],
    # cac_bot arm:=servo (the 4-servo arm, BOT_URDF 2026-12-20): it drives with the arm
    # TUCKED (bot_arm pose tuck: y >= -0.253, x <= 0.43 from base_footprint). Out in
    # carry/stow it reaches y -0.36, and with that footprint (y -0.38) the planner found
    # no way through dense seed 2's boulders, where this one does (2026-12-20).
    'cac_bot_servo': [
        (['local_costmap', 'local_costmap'], 'footprint', CAC_BOT_SERVO_FOOTPRINT),
        (['global_costmap', 'global_costmap'], 'footprint', CAC_BOT_SERVO_FOOTPRINT),
        (['planner_server'], 'GridBased', {'minimum_turning_radius': 0.40}),
        # RPP's collision check looks 1.0 s (0.28 m at full speed) along the commanded
        # arc, not 1.5 s: with 1.5 s the servo bot stalled 'collision ahead' for most of
        # the slalom/dense outbound legs, beside boulders the global path cleared
        # (2026-12-21 suites r6/r8: 47-920 stall messages a run vs 7-26 for cac_bot)
        (['controller_server'], 'FollowPath', {'max_allowed_time_to_collision_up_to_carrot': 1.0}),
    ],
}


def body_footprint(body):
    """'front,rear,left,right' (m from base_footprint; rear and right negative) -> the
    Nav2 footprint polygon string."""
    f, r, l, rt = (float(v) for v in body.split(','))
    if not (f > 0 > r and l > 0 > rt):
        raise RuntimeError(f"body must be 'front,rear,left,right' with rear and right negative, not '{body}'")
    return f'[[{f}, {l}], [{f}, {rt}], [{r}, {rt}], [{r}, {l}]]'


def resolved_params(src, use_sim_time, profile, model='rover', odom_topic='/odometry/filtered',
                    yolo=False, boulder_fill=False, body=''):
    """The yaml with use_sim_time in every node and the profile applied. One file
    for the container AND the components: the costmaps are child nodes of
    controller_server / planner_server and only see the container's params file."""
    with open(src) as f:
        doc = yaml.safe_load(f)

    # The yaml carries Humble's 'pkg/Class' plugin names (JetPack 6 runs
    # Humble); Jazzy's Nav2 only declares 'pkg::Class' and refuses the rest
    # ("class nav2_smac_planner/SmacPlannerHybrid ... does not exist").
    humble = os.environ.get('ROS_DISTRO', 'humble') == 'humble'

    def walk(d):
        for k, v in d.items():
            if k == 'ros__parameters':
                v['use_sim_time'] = use_sim_time
                if 'odom_topic' in v:      # whichever odometry is running (EKF, ICP, visual)
                    v['odom_topic'] = odom_topic
            if k == 'plugin' and not humble and isinstance(v, str) and v.startswith('nav2_'):
                d[k] = v.replace('/', '::')
            elif isinstance(v, dict):
                walk(v)
    walk(doc)
    if not yolo:
        # yolo_layer is a STATIC layer on /yolo/grid: with no detector running it never
        # gets a map, the global costmap never counts as current, and the planner
        # refuses every goal ("Costmap timed out waiting for update"; 2026-12-19,
        # drive-only sim run). So it is only in the costmap when YOLO runs.
        gp = doc['global_costmap']['global_costmap']['ros__parameters']
        gp['plugins'] = [p for p in gp['plugins'] if p != 'yolo_layer']
    if not boulder_fill:
        # the same for boulder_layer: only when scripts/boulder_fill.py runs
        gp = doc['global_costmap']['global_costmap']['ros__parameters']
        gp['plugins'] = [p for p in gp['plugins'] if p != 'boulder_layer']
    overrides = (PC_OVERRIDES if profile == 'pc' else []) + MODEL_OVERRIDES[model]
    if body:                       # the measured real robot's outline beats the model's
        fp = body_footprint(body)
        overrides = overrides + [(['local_costmap', 'local_costmap'], 'footprint', fp),
                                 (['global_costmap', 'global_costmap'], 'footprint', fp)]
    if overrides:
        for path, key, val in overrides:
            node = doc
            for k in path:
                node = node[k]
            p = node['ros__parameters']
            if isinstance(val, dict):
                p[key].update(val)
            else:
                p[key] = val
    out = tempfile.NamedTemporaryFile('w', prefix='nav2_rover_', suffix='.yaml', delete=False)
    yaml.safe_dump(doc, out)
    out.close()
    return out.name


def launch_setup(context):
    share = get_package_share_directory('cac_sim')
    a = context.launch_configurations
    profile = a['profile']
    if profile not in ('pc', 'jetson'):
        raise RuntimeError(f"profile must be pc or jetson, not '{profile}'")
    sim_time = a['use_sim_time'].lower() == 'true'
    if a['model'] not in MODEL_OVERRIDES:
        raise RuntimeError(f"model must be one of {sorted(MODEL_OVERRIDES)}, not '{a['model']}'")
    params = resolved_params(os.path.join(share, 'config', 'nav2_rover.yaml'), sim_time, profile,
                             a['model'], a['odom_topic'], a['yolo'].lower() == 'true',
                             a['boulder_fill'].lower() == 'true', a['body'])
    sim = {'use_sim_time': sim_time}
    bts = os.path.join(share, 'config', 'behavior_trees')

    def nav2(pkg, plugin, name, remaps=(), more=None):
        return ComposableNode(package=pkg, plugin=plugin, name=name,
                              parameters=[params, more or {}],
                              remappings=list(remaps))

    nodes = [
        ComposableNode(package='rtabmap_util', plugin='rtabmap_util::PointCloudXYZ', name='nav_depth_cloud',
                       parameters=[params],
                       remappings=[('depth/image', a['depth_topic']),
                                   ('depth/camera_info', a['depth_info_topic']),
                                   ('cloud', '/nav/depth_cloud')]),
        # The one colour cloud the Python nodes use (crater_detector.py, the
        # mission's pile finder): decimated here, in C++, from the same images
        # RTAB-Map takes. They used to read Gazebo's full /rgbd/points (848 x 480,
        # ~13 MB a message at 15 Hz), which cost each of them about a core just to
        # deserialize, and the real RealSense cloud is switched off to save the Jetson.
        ComposableNode(package='rtabmap_util', plugin='rtabmap_util::PointCloudXYZRGB', name='nav_rgb_cloud',
                       parameters=[params],
                       remappings=[('rgb/image', a['rgb_topic']),
                                   ('depth/image', a['depth_topic']),
                                   ('rgb/camera_info', a['depth_info_topic']),
                                   ('cloud', '/nav/rgb_cloud')]),
        # The pile finder's cloud: decimation 2 (~100k points), the density it was
        # tuned on (every 5th point of Gazebo's full cloud, ~81k). At 4, a dug-out
        # lane's thin remainder was 'no pile in view' (2026-12-11, schematic seed 1,
        # cycle 2). The mission subscribes only while it looks, and the component
        # publishes nothing while nobody subscribes.
        ComposableNode(package='rtabmap_util', plugin='rtabmap_util::PointCloudXYZRGB', name='nav_rgb_cloud_fine',
                       parameters=[params],
                       remappings=[('rgb/image', a['rgb_topic']),
                                   ('depth/image', a['depth_topic']),
                                   ('rgb/camera_info', a['depth_info_topic']),
                                   ('cloud', '/nav/rgb_cloud_fine')]),
        ComposableNode(package='rtabmap_util', plugin='rtabmap_util::ObstaclesDetection', name='nav_obstacles',
                       parameters=[params],
                       remappings=[('cloud', '/nav/depth_cloud'), ('obstacles', '/nav/obstacles'),
                                   ('ground', '/nav/ground'), ('proj_obstacles', '/nav/proj_obstacles')]),
        nav2('nav2_controller', 'nav2_controller::ControllerServer', 'controller_server',
             remaps=[('cmd_vel', 'cmd_vel_nav')]),
        nav2('nav2_planner', 'nav2_planner::PlannerServer', 'planner_server'),
        nav2('nav2_behaviors', 'behavior_server::BehaviorServer', 'behavior_server',
             remaps=[('cmd_vel', 'cmd_vel_nav')]),
        nav2('nav2_bt_navigator', 'nav2_bt_navigator::BtNavigator', 'bt_navigator',
             more={'default_nav_to_pose_bt_xml': os.path.join(bts, 'navigate_no_spin.xml'),
                   'default_nav_through_poses_bt_xml': os.path.join(bts, 'navigate_through_poses_no_spin.xml')}),
        # serves FollowWaypoints for the RViz Nav2 panel (launch/waypoint_gui.launch.py)
        nav2('nav2_waypoint_follower', 'nav2_waypoint_follower::WaypointFollower', 'waypoint_follower'),
        nav2('nav2_velocity_smoother', 'nav2_velocity_smoother::VelocitySmoother', 'velocity_smoother',
             remaps=[('cmd_vel', 'cmd_vel_nav'), ('cmd_vel_smoothed', a['cmd_vel_topic'])]),
        ComposableNode(package='nav2_lifecycle_manager', plugin='nav2_lifecycle_manager::LifecycleManager',
                       name='lifecycle_manager_navigation',
                       parameters=[sim, {'autostart': True, 'node_names': LIFECYCLE, 'bond_timeout': 10.0}]),
    ]
    return [ComposableNodeContainer(
        name='nav_container', namespace='', package='rclcpp_components',
        # one thread per component: a slow plan does not stall the controller
        executable='component_container_isolated',
        parameters=[params],
        composable_node_descriptions=nodes, output='screen')]


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        arg('use_sim_time', default_value='true', description='false on the real rover'),
        arg('profile', default_value='jetson', description="'jetson' (lighter) or 'pc'"),
        arg('body', default_value='',
            description="'front,rear,left,right' m from base_footprint (rear, right negative): the "
                        "robot's outer outline, replaces the model's footprint (real robot)"),
        arg('model', default_value='rover', description="'rover', 'cac_bot' or 'cac_bot_servo': footprint and turning radius"),
        arg('depth_topic', default_value='/rgbd/depth_image'),
        arg('depth_info_topic', default_value='/rgbd/camera_info'),
        arg('rgb_topic', default_value='/rgbd/image', description='colour image registered to depth_topic'),
        arg('cmd_vel_topic', default_value='/cmd_vel'),
        arg('odom_topic', default_value='/odometry/filtered',
            description='/odom_icp or /odom_visual with rtabmap odom_source:=icp|visual'),
        arg('yolo', default_value='false',
            description='true: the global costmap takes /yolo/grid (the cac_yolo detector must run, '
                        'or the planner refuses every goal)'),
        arg('boulder_fill', default_value='false',
            description='true: the global costmap takes /boulder/grid (scripts/boulder_fill.py must run, '
                        'or the planner refuses every goal)'),
        OpaqueFunction(function=launch_setup),
    ])
