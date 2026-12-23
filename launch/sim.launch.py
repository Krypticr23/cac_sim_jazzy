#!/usr/bin/env python3
"""
Bring up the CAC arena in Gazebo Harmonic with the rover spawned and bridged.

    ros2 launch cac_sim sim.launch.py

Then in a second terminal:

    ros2 launch cac_sim rtabmap.launch.py

Useful arguments:
    gui:=false          headless, much faster for batch runs
    x:=1.0 y:=2.5 yaw:=0.0   starting pose inside the starting zone
    world:=competition       the rulebook replica (scripts/gen_competition.py);
                             start zone is world x -4.5..-2.5, y -2.5..-0.5
    route_markers:=false     leave out the A/B/C demo marker stands

On route_markers: cac_arena.sdf carries exactly the four rule-legal
starting-zone markers and nothing else. The three A/B/C stands used by
marker_nav.launch.py are a separate model spawned at runtime, because seven
markers scattered across the arena is not a configuration the rulebook allows.
Turn them off for anything you intend to be representative of competition.

On the starting pose: the judges randomise start position AND heading
immediately before each attempt, so vary these between runs. If your stack
only works from one spawn pose you have not solved localisation, you have
memorised a map.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('cac_sim')
    # world:=competition selects worlds/competition.sdf, the rulebook replica
    # built by scripts/gen_competition.py. Both declare <world name="cac_arena">,
    # so every /world/cac_arena/... topic is the same whichever file is loaded.
    # world_file:=/abs/path.sdf overrides it: the arena variations
    # (scripts/arena_variants.py, autonomy.launch.py) are written per run.
    world_path = PythonExpression([
        "'", LaunchConfiguration('world_file'), "' or '", pkg_share, "/worlds/",
        LaunchConfiguration('world'), ".sdf'"])
    # model:=cac_bot selects urdf/cac_bot.urdf.xacro, the team's Fusion export;
    # the default is the stand-in, urdf/rover.urdf.xacro. Both keep the same
    # joint names and topics, so nothing below changes with the choice.
    xacro_path = PathJoinSubstitution(
        [pkg_share, 'urdf', [LaunchConfiguration('model'), '.urdf.xacro']])

    gui = LaunchConfiguration('gui')
    route_markers = LaunchConfiguration('route_markers')
    sand = LaunchConfiguration('sand')
    x = LaunchConfiguration('x')
    y = LaunchConfiguration('y')
    yaw = LaunchConfiguration('yaw')

    # Gazebo needs to resolve model:// URIs for the heightmap and marker textures.
    resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=os.path.join(pkg_share, 'models')
        + os.pathsep
        + os.environ.get('GZ_SIM_RESOURCE_PATH', ''),
    )

    # gate_side, gate_stroke, gate_jambs and gate_open_top only mean something to
    # cac_bot.urdf.xacro; xacro ignores an
    # argument the file does not declare, so it is safe to pass to either.
    # gate_side:=front (default) is the CAD as drawn and the team's design;
    # gate_side:=rear is a what-if with the floor turned round. An empty gate_stroke takes
    # that side's default (rear 0.18, front 0.13).
    robot_description = ParameterValue(
        Command(['xacro ', xacro_path, ' gate_side:=', LaunchConfiguration('gate_side'),
                 ' gate_stroke:=', LaunchConfiguration('gate_stroke'),
                 ' gate_jambs:=', LaunchConfiguration('gate_jambs'),
                 ' gate_open_top:=', LaunchConfiguration('gate_open_top'),
                 ' arm:=', LaunchConfiguration('arm'),
                 ' arm_mass_scale:=', LaunchConfiguration('arm_mass_scale'),
                 ' servo_torque_kgcm:=', LaunchConfiguration('servo_torque_kgcm'),
                 ' rear_camera:=', LaunchConfiguration('rear_camera')]),
        value_type=str)

    # gui:=false has to select a different command line, not just a different
    # flag: `gz sim` always starts the GUI, and only `gz sim -s` runs
    # the server alone. This argument used to be read and then ignored, which
    # made every "headless" measurement actually a GUI run.
    gazebo_gui = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-v', '3', world_path],
        output='screen',
        condition=IfCondition(gui),
    )

    gazebo_headless = ExecuteProcess(
        cmd=['gz', 'sim', '-s', '-r', '-v', '3', world_path],
        output='screen',
        condition=UnlessCondition(gui),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'cac_rover',
            '-x', x, '-y', y, '-z', '0.42',
            '-Y', yaw,
        ],
    )

    # The A -> B -> C demo marker stands, generated by
    # scripts/gen_route_markers.py. Spawned rather than baked into the world so
    # the world file stays rule-legal; see the module docstring.
    spawn_route_markers = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-file', os.path.join(pkg_share, 'models', 'route_markers', 'model.sdf'),
            '-name', 'route_markers',
        ],
        condition=IfCondition(route_markers),
    )

    # Loose sand chunks for the excavation demo, from scripts/gen_sand.py.
    # Spawned separately and off by default: 22 free rigid bodies cost solver
    # time every step, and most runs (mapping tours, traction sweeps) have no
    # use for them. Turn it on only for excavation work.
    spawn_sand = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-file', os.path.join(pkg_share, 'models', 'sand_pile', 'model.sdf'),
            '-name', 'sand_pile',
        ],
        condition=IfCondition(sand),
    )

    # Non-image topics. Harmonic type names are "gz.msgs.*".
    # '[' means Gazebo to ROS, ']' means ROS to Gazebo.
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/rgbd/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            # cac_bot's rear webcam (rear_camera:=true); nothing is bridged if it is off
            '/rear_cam/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            # 2D LiDAR (RPLidar class, tilted), frame lidar_link: the bare
            # gpu_lidar <topic> is the LaserScan, renamed /scan below.
            '/lidar@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            # Same rays as a cloud in lidar_link: the plane is tilted, so
            # these points are 3D and RTAB-Map can tell ground from rock.
            '/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/model/cac_rover/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            # Loader lift target, radians, ROS -> Gazebo (the bucket is fixed
            # to the arm). Maps to a JointPositionController in rover.urdf.xacro. These are the only
            # ROS-to-Gazebo topics besides /cmd_vel, so note the ']' direction:
            # bridging them the wrong way gives you a topic that exists, accepts
            # publications and does nothing at all.
            '/arm/lift_cmd@std_msgs/msg/Float64]gz.msgs.Double',
            # Rear hopper gate, radians, 0 shut; see loader_mission.py.
            '/hopper/gate_cmd@std_msgs/msg/Float64]gz.msgs.Double',
            # cac_bot arm:=servo: the four arm servos, radians, ROS -> Gazebo
            # (bot_arm servo_driver backend:=gazebo publishes them).
            '/arm/arm_yaw/cmd@std_msgs/msg/Float64]gz.msgs.Double',
            '/arm/arm_shoulder/cmd@std_msgs/msg/Float64]gz.msgs.Double',
            '/arm/arm_elbow/cmd@std_msgs/msg/Float64]gz.msgs.Double',
            '/arm/arm_wrist/cmd@std_msgs/msg/Float64]gz.msgs.Double',
        ],
        remappings=[
            # Ground truth pose, for evaluation only. Never let your autonomy
            # stack subscribe to this: it does not exist at competition.
            ('/model/cac_rover/pose', '/ground_truth/pose'),
            ('/lidar', '/scan'),
        ],
        parameters=[{'use_sim_time': True}],
    )

    # Gazebo's own RGB-D cloud, full 848 x 480 (~13 MB a message at 15 Hz). Off by
    # default: nothing in the stack reads it any more (the Python nodes take the
    # decimated /nav/rgb_cloud from nav.launch.py), and converting it was a large
    # part of the bridge's CPU. rgbd_points:=true for debugging in RViz.
    points_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='rgbd_points_bridge',
        output='screen',
        arguments=['/rgbd/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rgbd_points')),
    )

    # Images go through the dedicated image bridge, which handles compression
    # and the depth encoding properly.
    image_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        output='screen',
        arguments=['/rgbd/image', '/rgbd/depth_image', '/rear_cam/image'],
        parameters=[{'use_sim_time': True}],
    )

    return LaunchDescription([
        # Whole camera frames over shared memory (config/fastdds_large_images.xml).
        # Without it the 848x480 colour (1.2 MB) and depth (1.6 MB) frames went over
        # UDP fragments and most never arrived: measured 2026-12-11 in an autonomy
        # run, a subscriber got ~1.3 colour and ~0.3 depth frames a second of the
        # camera's 15, and almost never a colour/depth pair with the same stamp.
        # RTAB-Map, STVL and every depth consumer ran on those leftovers. Set here so
        # it reaches every process this launch (or one including it) starts; a
        # terminal outside needs the same variable to see the frames.
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                               os.path.join(get_package_share_directory('cac_sim'), 'config',
                                            'fastdds_large_images.xml')),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rgbd_points', default_value='false',
                              description="bridge Gazebo's full-resolution /rgbd/points (debug only)"),
        DeclareLaunchArgument('world', default_value='cac_arena'),
        DeclareLaunchArgument('world_file', default_value='',
                              description='absolute .sdf path; overrides world:= when set'),
        # Middle of the arena's usable area. The arena is centred on the world
        # origin, and NOT the origin itself: the support column stands there, and
        # the whole obstacle field is in the west half. See the long note in
        # config/route.yaml; these stay in step with start_x / start_y there, which
        # gen_route_markers.py uses to aim marker A.
        DeclareLaunchArgument('x', default_value='2.05'),
        DeclareLaunchArgument('y', default_value='-1.0'),
        # FACING MARKER A. The camera's horizontal FOV is 87 deg, so it sees
        # +-43.5 deg, and with yaw 0 the re-centred route put marker A at +74 deg:
        # outside the frame. The mission therefore started in SEARCH and never
        # left it, and because turn-in-place translates this chassis 0.04-0.22 m
        # per 300 deg, it walked 2.5 m to the arena edge over one leg timeout.
        # 1.298 rad is the start -> A heading from config/route.yaml. Judges
        # randomise the start heading, so this is a demo convenience, not a thing
        # to rely on; gen_route_markers.py --check-only now warns if A is out of
        # frame from the declared start pose.
        DeclareLaunchArgument('yaw', default_value='1.298'),
        DeclareLaunchArgument('route_markers', default_value='true'),
        DeclareLaunchArgument('sand', default_value='false'),
        DeclareLaunchArgument('model', default_value='rover'),
        DeclareLaunchArgument('gate_side', default_value='front'),
        DeclareLaunchArgument('gate_stroke', default_value=''),
        DeclareLaunchArgument('gate_jambs', default_value='true'),
        DeclareLaunchArgument('gate_open_top', default_value='152.1'),
        DeclareLaunchArgument('arm', default_value='true',
                              description='cac_bot: false = no loader arm or gate (chassis + sensors); '
                                          'servo = the 4-servo arm (BOT_URDF, 2026-12-20)'),
        DeclareLaunchArgument('arm_mass_scale', default_value='0.35',
                              description='arm:=servo: link mass = CAD x this'),
        DeclareLaunchArgument('servo_torque_kgcm', default_value='60',
                              description='arm:=servo: servo torque limit'),
        DeclareLaunchArgument('rear_camera', default_value='true',
                              description='cac_bot: the rear webcam (/rear_cam/image), for the tags behind'),
        resource_path,
        gazebo_gui,
        gazebo_headless,
        robot_state_publisher,
        spawn,
        spawn_route_markers,
        spawn_sand,
        bridge,
        points_bridge,
        image_bridge,
    ])
