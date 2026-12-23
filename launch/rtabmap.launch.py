#!/usr/bin/env python3
"""
RTAB-Map for the CAC arena.

    ros2 launch cac_sim rtabmap.launch.py                      # LiDAR + RealSense, wheel+IMU odometry
    ros2 launch cac_sim rtabmap.launch.py odom_source:=icp     # LiDAR ICP odometry
    ros2 launch cac_sim rtabmap.launch.py odom_source:=visual  # RGB-D visual odometry
    ros2 launch cac_sim rtabmap.launch.py odom_source:=mixed   # EKF: speed from wheels AND visual odometry
    ros2 launch cac_sim rtabmap.launch.py lidar:=false         # camera-only, the old setup

SENSORS
-------
RealSense D455-class RGB-D on the mast at 0.60 m, and a 2D RPLidar-class
scanner on the mast top at 0.90 m PITCHED 17 deg DOWN, so its plane meets the
ground ~2.9 m ahead (rover.urdf.xacro). The RealSense also feeds a YOLO
obstacle detector (scripts/yolo_obstacles.py, run separately) as a backup.
With lidar:=true (default):

  * every map node carries the tilted scan as a 3D cloud (/lidar/points);
  * links are registered VISUALLY (Reg/Strategy 0), NOT by ICP on the scan:
    one line across sand is a poor thing to register, and the walls, the one
    big structure, are off limits. (Level at 0.30 m, 2026-10-17, a scan was
    161 self-hits inside 0.22 m and 8 beyond 1.2 m, and 2D ICP on it took
    the SLAM pose to 0.30 m error in 47 s.);
  * the occupancy grid is built from DEPTH only (Grid/Sensor 1) since
    2026-12-11, see LIDAR_PARAMS. It was both (Grid/Sensor 2): the scan line
    2.9 m+ ahead and out to the sides, depth for the near field. Ground and
    obstacle are split by SURFACE NORMALS, not height. A height split
    (NormalsSegmentation false, MaxGroundHeight 0.12) was tried 2026-10-18 and
    one frame with the chassis ~4-5 deg nose-down turned the whole floor ahead
    into 1766 obstacle points. Reprocessing the same run (rtabmap-reprocess
    --Grid/...) scored, against truth, boulders found / false cells inside the
    arena:  combined, height split 6/9, 448;  lidar only 4/9, 18;  RealSense
    only, normals 8/9, 8;  combined, normals + 1.8 m footprint 8/9, 8.

THE WALL RULE. "The walls shall not be used for the purposes of mapping
autonomous navigation", and the team must prove it to the inspection judges.
A 360 deg scanner in a 9 x 5 m bin sees the walls in every scan, and ICP will
lock onto them, because on flat sand they are the best structure in view.
lidar_range_max caps the range used for registration, and the grid too when the
scan feeds it (grid_sensor 0 or 2; the depth-only grid stays at 4 m). It is 0
(off) by default, so the sim map is honest about what the sensor sees; agree
the real value with the judges, and re-check localisation with it set,
because once the walls are gone ICP has only the boulders and the column.

WHICH ODOMETRY SOURCE
---------------------
Start with 'wheel'. RTAB-Map still does the visual loop closure and still
builds the map, it just takes its motion prior from the EKF instead of from
image features. This separates two failure modes that are miserable to debug
together.

Then switch to 'visual' and watch it break, because on dry tilled sand it
probably will. That failure is the interesting part: it tells you how much
your localisation depends on the boulders, the column and the two markers
rather than on ground texture. On the real arena wheel odometry will also be
worse than sim, because sand slip is not modelled well.

The honest answer for competition is likely both, fused, with the markers
anchoring absolute pose whenever they are in view.

    ros2 run rqt_image_view rqt_image_view          # check the camera first
    ros2 topic hz /odometry/filtered                # then check odom is alive
    ros2 topic hz /odom_visual                      # ...or this one in visual mode
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Shared frame and topic wiring.
COMMON = {
    'frame_id': 'base_footprint',
    'odom_frame_id': 'odom',
    'subscribe_depth': True,
    'subscribe_rgb': True,
    'approx_sync': True,
    # 0.02 was fine for RGB + depth, which share stamps. The LiDAR runs at
    # 10 Hz against the camera's 15, so a matching cloud can be up to 50 ms
    # away and at 0.02 most frames would find no partner.
    'approx_sync_max_interval': 0.05,
    'qos_image': 2,
    'qos_camera_info': 2,
    'qos_imu': 2,
}

# Sim topic names; the real rover passes the RealSense ones (rover_real.launch.py).
TOPIC_DEFAULTS = {
    'rgb_topic': '/rgbd/image',
    'depth_topic': '/rgbd/depth_image',
    'camera_info_topic': '/rgbd/camera_info',
    'imu_topic': '/imu',
    'wheel_odom_topic': '/odom',
    'scan_cloud_topic': '/lidar/points',
    'scan_topic': '/scan',
}

# RTAB-Map core parameters, tuned for a small sandy arena with sparse geometry.
RTABMAP_PARAMS = {
    # --- Registration -------------------------------------------------------
    # Visual registration with lidar:=false; LIDAR_PARAMS switches it to ICP.
    'Reg/Strategy': '0',
    'Reg/Force3DoF': 'true',          # planar arena, lock roll/pitch/z
    # 25, not 12: on bare sand a 12-inlier match is not evidence of anything.
    'Vis/MinInliers': '25',
    'Vis/InlierDistance': '0.1',

    # --- Loop closure -------------------------------------------------------
    # The arena is 9x5 m and largely self-similar sand. Aggressive loop closure
    # will happily match one patch of sand to another and wreck the graph.
    # Keep the acceptance bar high.
    'RGBD/LoopClosureReextractFeatures': 'true',
    'RGBD/OptimizeFromGraphEnd': 'false',
    # OFF. A proximity link matched the dig face across two cycles, but the
    # bucket had cut that face 0.46 m back in between: the link said 0.11 m,
    # truth 0.90 m, and the pose spiked to 0.82 m error (runs 10 and 11, both
    # mid-dig). Reprocessed runs 10/11 without it: worst graph error 0.39/0.62
    # -> 0.39/0.45 m, mean unchanged (~0.24 m). Appearance loop closure stays.
    'RGBD/ProximityBySpace': 'false',
    'RGBD/AngularUpdate': '0.05',
    'RGBD/LinearUpdate': '0.05',
    'Rtabmap/LoopThr': '0.15',
    # Reject a loop closure when the optimised graph strains a link by over 1 sigma
    # (default 3). On sand, a pile view can match the start with 25+ inliers: such
    # false closures snapped the map 3-6 m in 3 of 12 sim runs (2026-12-14:
    # schematic, crowded, crater_route) and the rover drove onto a wall. Reprocessing
    # 5 of those databases: at 3.0, 4 false closures were kept; at 1.0, none, and the
    # true ones were kept (54/54, 75/76, 293/297, 327/323). Vis/MinInliers 40
    # stopped none of them, and MinInliersDistribution 0.05 dropped most true ones.
    'RGBD/OptimizeMaxError': '1.0',
    # No loop closures against the last 30 nodes (~15 s of driving), where
    # wheel+gyro odometry is better than any visual match on sand. 2026-10-20 a
    # closure between nodes 11 apart (48->59) put two views 1.13 m apart (truth;
    # odometry said 1.12) at the same spot, and the SLAM pose jumped from 0.21 to
    # 0.91 m error and never came back. With STMSize 30 that pair cannot be tried.
    # Reprocessing the run: boulders 8/9 either way, false cells 215 -> 182.
    'Mem/STMSize': '30',
    'Mem/RehearsalSimilarity': '0.30',

    # --- Occupancy grid -----------------------------------------------------
    # Grid/FromDepth no longer exists in rtabmap 0.23 (it was silently
    # ignored); Grid/Sensor replaced it: 0 scan, 1 depth, 2 both.
    'Grid/Sensor': '1',
    'Grid/3D': 'false',
    'Grid/CellSize': '0.05',
    # 4 m (was 6). Past ~4 m the depth camera's ground rows have no reliable surface
    # normal and came out as streaks of 'obstacle' straight across the arena, which
    # left no path (slalom seed 1, 2026-12-14). Reprocessing that run's database:
    # 6 m 1733 occupied cells with the streaks, 4 m 602 with them gone and both
    # boulder rows still there. Nav2 replans at 1 Hz as the rover closes in.
    'Grid/RangeMax': '4.0',
    'Grid/NormalsSegmentation': 'true',
    'Grid/MaxGroundAngle': '25',      # sand slopes and crater rims count as ground
    'Grid/MaxObstacleHeight': '1.2',
    'Grid/MinGroundHeight': '-0.35',  # see the crater note in the README
    'Grid/RayTracing': 'true',
    # Drop obstacle points with fewer than 8 others within 0.1 m. Inside 4 m the
    # far ground rows still gave scattered false cells, an arc 3.4-4.0 m out that
    # closed the slalom corridor (2026-12-21, servo bot, slalom seed 2: 210 of 612
    # occupied cells false). Reprocessing against truth, false cells / boulders kept:
    # slalom 2 210 -> 17 (8/8), slalom 1 99 -> 20 (12/12), dense 2 51 -> 42 (11/11),
    # random 2 70 -> 58 (9/9). A 3.5 m range instead cut slalom 2 to 34 but lost
    # 2 of its 8 boulders; MaxGroundAngle 35 barely helped (192).
    'Grid/NoiseFilteringRadius': '0.1',
    'Grid/NoiseFilteringMinNeighbors': '8',

    # --- Memory -------------------------------------------------------------
    'Mem/IncrementalMemory': 'true',
    'Mem/InitWMWithAllNodes': 'false',
    'Rtabmap/DetectionRate': '2.0',
}

# Added on top of RTABMAP_PARAMS with lidar:=true. The Icp/* values are used
# by odom_source:=icp only (point-to-point: one plane has no useful normals).
LIDAR_PARAMS = {
    'subscribe_scan_cloud': True,
    'Reg/Strategy': '0',              # visual links; the scan is for the grid, see above
    # Depth only (was 2, scan + depth). On the 2027 arena's rough, sloped sand the
    # tilted scan's ground line (~2.9 m out) has no reliable surface normal and much
    # of it was classed as obstacle: straight false walls across the map that
    # choked the planner. Reprocessing random seed 1's database (2026-12-11):
    # scan + depth 948 occupied cells with those lines, depth only 845 with none
    # and every boulder still there, scan only 721 that are mostly lines. The scan
    # is still recorded with each node.
    'Grid/Sensor': '1',
    # Self-hits: the grid drops anything inside the footprint box, which is
    # centred on base_footprint. 1.8 m long so it covers the bucket folded up
    # over the front in TRAVEL pose (0.65-0.85 m ahead, 0.85 m up): at 1.3 m it
    # did not, and every node stamped the bucket into the map, a band of false
    # obstacles along the whole path. Costs nothing ahead: the RealSense sees
    # the ground from ~1 m out and the tilted scan from 2.9 m. The bucket in
    # CARRY pose (~1.6 m out, low) is still outside it.
    'Icp/RangeMin': '1.2',            # icp_range_min:= overrides (level lidar: 0.3)
    'Grid/FootprintLength': '1.8',
    'Grid/FootprintWidth': '0.9',
    'Grid/FootprintHeight': '1.3',
    'Mem/LaserScanVoxelSize': '0.05',
    'Icp/VoxelSize': '0.05',
    'Icp/PointToPlane': 'false',
    'Icp/MaxCorrespondenceDistance': '0.3',
    'Icp/Iterations': '30',
    'Icp/Epsilon': '0.001',
    'Icp/MaxTranslation': '1.0',
    'Icp/CorrespondenceRatio': '0.2',
    'Icp/Strategy': '1',              # libpointmatcher
    'Icp/OutlierRatio': '0.7',
}

# icp_odometry, odom_source:=icp. Frame-to-map against a local scan map.
ICP_ODOM_PARAMS = {
    'Odom/Strategy': '0',
    'Odom/ScanKeyFrameThr': '0.6',
    'OdomF2M/ScanSubtractRadius': '0.1',
    'OdomF2M/ScanMaxSize': '15000',
    'Odom/ResetCountdown': '1',
    'Reg/Force3DoF': 'true',
}

VIS_ODOM_PARAMS = {
    'Odom/Strategy': '0',             # frame-to-map
    'Odom/GuessMotion': 'true',
    'Vis/MinInliers': '10',
    'Vis/MaxFeatures': '1200',        # sand is feature poor, take what you can
    'OdomF2M/MaxSize': '2000',
    'Odom/ResetCountdown': '1',       # recover rather than sit dead
    'Reg/Force3DoF': 'true',
}

# profile:=jetson, on top of everything above, for a Jetson Orin Nano (6x A78AE,
# 8 GB shared with the GPU, which YOLO is also using). Checked 2026-10-20 by
# reprocessing run 14's database at these settings (rtabmap-reprocess -skip 1
# for the 1 Hz rate) and scoring against truth -- see README, "Jetson Orin Nano".
JETSON_PARAMS = {
    'Rtabmap/DetectionRate': '1.0',   # map nodes at 1 Hz, not 2: half the work
    # STMSize is counted in nodes: 15 at 1 Hz is the same ~15 s window as 30 at 2 Hz
    'Mem/STMSize': '15',
    'Kp/MaxFeatures': '300',          # loop-closure words per image (default 500)
    'Vis/MaxFeatures': '600',         # registration features (default 1000)
    'Grid/DepthDecimation': '4',      # (the default; stated because it matters)
}


def MIXED_EKF():
    """odom_source:=mixed: the EKF also takes forward speed from rgbd_odometry.

    Heading stays the gyro's alone. Speed comes from both, each weighted by the
    variance it reports: the wheels a fixed 0.02 (rover_bridge / the sim's
    plugin), visual odometry its own, small while it tracks and 9999 when it is
    lost, so it leads on textured ground (and catches the wheels slipping in
    sand) and the wheels carry on wherever it loses the ground. Both pass through
    scripts/speed_check.py first, which puts a floor under each variance (the sim
    plugin reports 0, rgbd_odometry ~3e-6: either would shut the other out) and
    drops lost camera frames and the camera's speed while the rover is stopped or
    spinning on the spot; see there.
    """
    return {
        'odom0': '/speed_check/wheel',
        'odom1': '/speed_check/visual',
        'odom1_config': [False, False, False,
                         False, False, False,
                         True, False, False,      # vx only: vy is pinned by the wheels, yaw by the gyro
                         False, False, False,
                         False, False, False],
        'odom1_differential': False,
        'odom1_queue_size': 5,
        # the camera's speed arrives ~0.1 s after the wheels': without this the EKF
        # takes it as news about now, and the fused distance overshot both inputs
        # (sim, 3.69 m against 3.61 wheels / 3.48 camera / 3.40 true)
        'smooth_lagged_data': True,
        'history_length': 1.0,
    }


def launch_setup(context):
    odom_source = LaunchConfiguration('odom_source').perform(context)
    if odom_source not in ('wheel', 'mixed', 'visual', 'icp'):
        raise RuntimeError(f"odom_source must be wheel, mixed, visual or icp, not '{odom_source}'")
    odom_linear_variance = float(LaunchConfiguration('odom_linear_variance').perform(context))
    use_viz = LaunchConfiguration('viz').perform(context).lower() == 'true'
    use_lidar = LaunchConfiguration('lidar').perform(context).lower() == 'true'
    range_max = LaunchConfiguration('lidar_range_max').perform(context)
    db_path = os.path.expanduser(LaunchConfiguration('database_path').perform(context))
    sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    profile = LaunchConfiguration('profile').perform(context)
    if profile not in ('pc', 'jetson'):
        raise RuntimeError(f"profile must be pc or jetson, not '{profile}'")
    lidar_input = LaunchConfiguration('lidar_input').perform(context)
    if lidar_input not in ('cloud', 'scan'):
        raise RuntimeError(f"lidar_input must be cloud or scan, not '{lidar_input}'")
    t = {k: LaunchConfiguration(k).perform(context) for k in TOPIC_DEFAULTS}
    remaps = [('rgb/image', t['rgb_topic']), ('depth/image', t['depth_topic']),
              ('rgb/camera_info', t['camera_info_topic']), ('imu', t['imu_topic'])]
    common = {**COMMON, 'use_sim_time': sim_time}
    if odom_source == 'icp' and not use_lidar:
        raise RuntimeError('odom_source:=icp needs lidar:=true')

    # Points at whichever source is actually publishing: the EKF in wheel mode,
    # rgbd_odometry / icp_odometry otherwise (the EKF is then not launched and
    # /odometry/filtered has no publisher at all). Note this only takes effect
    # if COMMON drops 'odom_frame_id' — while that is set, both rtabmap and
    # rtabmap_viz read odometry from TF and ignore the topic.
    icp_range_min = LaunchConfiguration('icp_range_min').perform(context)
    icp_ratio = LaunchConfiguration('icp_ratio').perform(context)
    odom_topic = {'wheel': '/odometry/filtered', 'mixed': '/odometry/filtered',
                  'visual': '/odom_visual', 'icp': '/odom_icp'}[odom_source]

    grid_sensor = LaunchConfiguration('grid_sensor').perform(context)
    if grid_sensor not in ('0', '1', '2'):
        raise RuntimeError(f"grid_sensor must be 0 (scan), 1 (depth) or 2 (both), not '{grid_sensor}'")
    slam_params = {**common, **RTABMAP_PARAMS}
    # The scan feeds RTAB-Map's grid and nothing else here (links are visual,
    # ProximityBySpace is off; icp_odometry takes /scan on its own). With a
    # depth-only grid, taking it anyway only made rtabmap sync three streams
    # instead of two and store a scan with every node.
    rtabmap_takes_scan = use_lidar and grid_sensor != '1'
    if use_lidar:
        slam_params.update(LIDAR_PARAMS)
        slam_params['Grid/Sensor'] = grid_sensor
        slam_params['Icp/RangeMax'] = range_max
        slam_params['Icp/RangeMin'] = icp_range_min
        slam_params['Icp/CorrespondenceRatio'] = icp_ratio
        if grid_sensor != '1' and float(range_max) > 0:
            # the lidar's cap only matters to the grid when the scan feeds it
            slam_params['Grid/RangeMax'] = range_max
        if not rtabmap_takes_scan:
            slam_params.pop('subscribe_scan_cloud')
        elif lidar_input == 'cloud':
            # the sim's /lidar/points
            remaps.append(('scan_cloud', t['scan_cloud_topic']))
        else:
            # a real RPLidar's LaserScan; RTAB-Map puts it in 3D through the
            # lidar_link TF, so the 17 deg tilt is handled the same way
            slam_params.pop('subscribe_scan_cloud')
            slam_params['subscribe_scan'] = True
            remaps.append(('scan', t['scan_topic']))
    if profile == 'jetson':
        slam_params.update(JETSON_PARAMS)
    nodes = []

    # ---- Wheel + IMU EKF, the default odometry source ----------------------
    ekf_params = {
        'use_sim_time': sim_time,
        'frequency': 50.0,
        'two_d_mode': True,
        'publish_tf': True,
        'odom_frame': 'odom',
        'base_link_frame': 'base_footprint',
        'world_frame': 'odom',
        'odom0': t['wheel_odom_topic'],
        # vx, vy from the wheels. NOT vyaw: skid-steer wheels over-report
        # yaw rate ~3.6x (measured 2026-08-30) and, fused next to the gyro,
        # they won -- 2026-10-17 the EKF ended a 2-cycle mission 76 deg off
        # heading and 2.1 m off position, which smeared the whole map.
        # Heading comes from the gyro alone.
        'odom0_config': [False, False, False,
                         False, False, False,
                         True, True, False,
                         False, False, False,
                         False, False, False],
        'odom0_differential': False,
        'imu0': t['imu_topic'],
        # Yaw rate ONLY. NO absolute orientation: that would be a heading
        # reference the rules do not let us have, and this IMU has no
        # magnetometer anyway.
        #
        # ax is deliberately NOT fused (was True until 2026-08-30, and it
        # was the reason this filter drifted worse than its own raw input).
        # two_d_mode forces roll and pitch to zero, so
        # imu0_remove_gravitational_acceleration subtracts a straight-down
        # (0,0,g) and leaves the whole horizontal component of gravity
        # behind whenever the rover is actually tilted. Measured on a
        # 3.09 deg slope: stationary ax reads -0.522 m/s^2 against a
        # predicted g*sin(3.09deg) = 0.529. The EKF double-integrated that
        # into ~950 m of drift per minute of tilt. On sand the rover is
        # tilted essentially all the time, so never turn this back on
        # while two_d_mode is set.
        'imu0_config': [False, False, False,
                        False, False, False,
                        False, False, False,
                        False, False, True,
                        False, False, False],
        'imu0_differential': False,
        'imu0_remove_gravitational_acceleration': True,
    }
    ekf = Node(package='robot_localization', executable='ekf_node', name='ekf_odom',
               output='screen', parameters=[ekf_params])

    # ---- RGB-D visual odometry, the alternative ----------------------------
    rgbd_odometry = Node(
        package='rtabmap_odom',
        executable='rgbd_odometry',
        name='rgbd_odometry',
        output='screen',
        parameters=[{**common, **VIS_ODOM_PARAMS}],
        # Default output is plain 'odom', which is already the Gazebo wheel
        # encoder bridge topic. Leaving it there puts two publishers on one
        # topic and the consumer sees them interleaved.
        remappings=remaps[:4] + [('odom', '/odom_visual')],
    )

    # ---- LiDAR ICP odometry ------------------------------------------------
    # Same caveat as visual: on open sand with the walls cropped away, ICP has
    # little to hold on to. Compare all three against /ground_truth/pose.
    icp_odometry = Node(
        package='rtabmap_odom',
        executable='icp_odometry',
        name='icp_odometry',
        output='screen',
        parameters=[{'frame_id': 'base_footprint', 'odom_frame_id': 'odom',
                     'use_sim_time': sim_time, 'qos_scan': 2, 'subscribe_scan': True,
                     **{k: v for k, v in LIDAR_PARAMS.items() if k.startswith('Icp/')},
                     'Icp/RangeMax': range_max,
                     'Icp/RangeMin': icp_range_min,
                     'Icp/CorrespondenceRatio': icp_ratio,
                     **ICP_ODOM_PARAMS}],
        remappings=[('scan', t['scan_topic']), ('odom', '/odom_icp')],
    )
    # ---- mixed: the EKF also fuses visual odometry's forward speed ----------
    # Heading stays with the gyro. The EKF alone owns odom->base_footprint, and
    # when the camera loses tracking it publishes nothing: wheels carry on.
    ekf_mixed = Node(
        package='robot_localization', executable='ekf_node', name='ekf_odom', output='screen',
        parameters=[{**ekf_params, **MIXED_EKF(),
            'odom1_twist_rejection_threshold': 2.0,           # drop visual jumps
        }],
    )
    rgbd_mixed = Node(
        package='rtabmap_odom', executable='rgbd_odometry', name='rgbd_odometry', output='screen',
        parameters=[{**common, **VIS_ODOM_PARAMS, 'publish_tf': False,
                     'odom_frame_id': 'odom_visual', 'publish_null_when_lost': False}],
        remappings=remaps[:4] + [('odom', '/odom_visual')],
    )
    speed_check = ExecuteProcess(
        cmd=['python3', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts', 'speed_check.py'),
             '--ros-args', '-r', '__node:=speed_check', '-p', f'use_sim_time:={sim_time}'],
        name='speed_check', output='screen')
    nodes.extend({'wheel': [ekf], 'mixed': [ekf_mixed, rgbd_mixed, speed_check],
                  'visual': [rgbd_odometry], 'icp': [icp_odometry]}[odom_source])

    # ---- SLAM --------------------------------------------------------------
    rtabmap = Node(
        package='rtabmap_slam',
        executable='rtabmap',
        name='rtabmap',
        output='screen',
        parameters=[{**slam_params,
                     # Odometry comes from TF, which carries no covariance, so
                     # this fixed per-link variance is all RTAB-Map knows about
                     # how wrong each odometry step can be.
                     'odom_tf_linear_variance': odom_linear_variance,
                     'database_path': db_path}],
        remappings=remaps + [('odom', odom_topic)],
        arguments=['-d'],   # delete the previous database on start
    )

    # viz:=false for batch evaluation runs. rtabmap_viz is a passive
    # subscriber, so dropping it does not change what RTAB-Map computes -- but
    # it is a Qt/GPU client, and leaving it out keeps an automated sweep from
    # opening a window per run and from competing for the GPU with the sim.
    viz = Node(
        package='rtabmap_viz',
        executable='rtabmap_viz',
        name='rtabmap_viz',
        output='screen',
        parameters=[{**common, 'subscribe_scan_cloud': rtabmap_takes_scan and lidar_input == 'cloud',
                     'subscribe_scan': rtabmap_takes_scan and lidar_input == 'scan'}],
        remappings=remaps + [('odom', odom_topic)],
    )
    nodes.append(rtabmap)
    if use_viz:
        nodes.append(viz)
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'odom_source', default_value='wheel',
            description="'wheel' for EKF wheel+IMU, 'visual' for RGB-D, 'icp' for LiDAR ICP, "
                        "'mixed' for the EKF with forward speed from the wheels AND visual odometry"),
        DeclareLaunchArgument(
            # 1e-4, not 1e-3: at 1e-3 (3 cm a link) a FALSE loop closure 134 nodes back
            # spread its 3 m error at ~2 cm a link, under 1 sigma everywhere, so
            # RGBD/OptimizeMaxError let it through and the map jumped 3.07 m (2026-12-20,
            # slalom seed 2; random seed 2: 0.97 m). Reprocessing 4 runs' databases at 1e-4:
            # both false closures rejected, the true ones kept (27/28, 75/73, 118/116, 93/100).
            'odom_linear_variance', default_value='0.0001',
            description='per-link odometry variance, m^2, when odometry is read from TF'),
        DeclareLaunchArgument(
            'icp_range_min', default_value=LIDAR_PARAMS['Icp/RangeMin'],
            description='m; drop nearer scan points (1.2 for the tilted mast scan, ~0.3 for a level one)'),
        DeclareLaunchArgument(
            'icp_ratio', default_value=LIDAR_PARAMS['Icp/CorrespondenceRatio'],
            description='min matched fraction to accept a scan (real level A2M12 at rest: 0.23-0.28, '
                        'so 0.2 reset as soon as it moved; 0.1 = the rtabmap default)'),
        DeclareLaunchArgument(
            'database_path', default_value='~/.ros/rtabmap.db',
            description='RTAB-Map database; give parallel runs their own, or they overwrite each other'),
        DeclareLaunchArgument(
            'viz', default_value='true',
            description='run rtabmap_viz; false for headless batch runs'),
        DeclareLaunchArgument(
            'lidar', default_value='true',
            description='use the 3D LiDAR for registration and the grid; false is camera-only'),
        DeclareLaunchArgument(
            'lidar_range_max', default_value='0.0',
            description='LiDAR range cap for ICP and the grid, m, 0 = off; see the wall rule above'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='true', description='false on the real rover'),
        DeclareLaunchArgument(
            'profile', default_value='pc',
            description="'pc', or 'jetson' for a Jetson Orin Nano (lighter, 1 Hz map nodes)"),
        DeclareLaunchArgument(
            'grid_sensor', default_value=LIDAR_PARAMS['Grid/Sensor'],
            description="with lidar:=true, what builds the grid: 0 scan, 1 depth (sim default: "
                        "the tilted scan's ground line made false walls), 2 both. With 1, rtabmap "
                        "does not subscribe to the scan at all"),
        DeclareLaunchArgument(
            'lidar_input', default_value='cloud',
            description="'cloud' = the sim's PointCloud2, 'scan' = a real RPLidar LaserScan"),
        *[DeclareLaunchArgument(k, default_value=v) for k, v in TOPIC_DEFAULTS.items()],
        OpaqueFunction(function=launch_setup),
    ])
