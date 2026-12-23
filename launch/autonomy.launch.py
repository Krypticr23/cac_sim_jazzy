#!/usr/bin/env python3
"""
FULL AUTONOMY on an arena variation: world, rover, SLAM, Nav2, localisation,
crater detection, the dig pile and the sensor-only mission, in one launch.

    ros2 launch cac_sim autonomy.launch.py                         # rulebook schematic
    ros2 launch cac_sim autonomy.launch.py variant:=random seed:=3
    ros2 launch cac_sim autonomy.launch.py variant:=slalom seed:=2 gui:=false evaluate:=true
    ros2 launch cac_sim autonomy.launch.py arm:=servo              # the 4-servo arm robot
    python3 scripts/arena_variants.py --list                       # the variants

Order of things (sim time):
    0 s   arena_variants.py writes <run_dir>/world.sdf + layout.json and
          gz sim loads it; cac_bot spawned at the layout's random start pose
          (gate_stroke 0.14, no jambs: the what-if gate that lets cubes out)
    0 s   RTAB-Map + EKF (rtabmap.launch.py, wheel odometry + gyro, no viz),
          Nav2 (nav.launch.py model:=cac_bot), marker_localizer.py,
          crater_detector.py, arena_keepout.py
    8 s   the dig pile: spawn_cubes.py at the layout's pile position
    mission_delay  autonomous_mission.py (mission:=false to drive it yourself)
    evaluate:=true evaluate_run.py alongside, writing <run_dir>/result.json

arm:=servo (the BOT_URDF robot, 2026-12-20): cac_bot arm:=servo, Nav2 footprint
cac_bot_servo, bot_arm's servo_driver (backend gazebo) for the arm, a pile of
5 cm cubes (10 cm ones do not fit the 9 cm collector) and the mission with
--arm servo. All physics, nothing scripted: the collector digs 15 mm under grade
(it passes through the terrain, the cubes do not) and curls them up.

THE AUTONOMY STACK NEVER READS layout.json OR /ground_truth/pose: the start
pose goes to Gazebo only, and the pile position to the spawner only. The
evaluator reads both; it is the referee, not part of the rover.
"""

import json
import os
import sys

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, '..', 'scripts'))


def lidar_mode(v):
    """lidar:= off | assist | full (false = off, true = full).
    off     no lidar at all: the camera does everything
    assist  the lidar runs but only as a BACKUP to the camera slip check, its points
            wall-masked; not in the map, not for odometry. Unplugged or stale: ignored
    full    the old setup: scan into RTAB-Map's grid, odom_source:=icp allowed, the
            slip check on the raw scan (walls included: not for the 2027 competition)"""
    m = {'false': 'off', 'true': 'full', 'no': 'off', 'none': 'off'}.get(v.strip().lower(), v.strip().lower())
    if m not in ('off', 'assist', 'full'):
        raise RuntimeError(f"lidar must be off, assist or full (or false / true), not {v!r}")
    return m


def launch_setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ('variant', 'seed', 'run_dir', 'gui', 'mission', 'mission_delay', 'evaluate', 'cycles',
          'scoops', 'time_limit', 'rtabmap_profile', 'tag_family', 'berm', 'arena', 'record',
          'drive_only', 'nose', 'yolo_layer', 'boulder_fill', 'tag_top', 'arm', 'arm_gui', 'curls',
          'tag_layout', 'lidar', 'wall_mask', 'odom_source', 'rear_camera')}
    lidar = lidar_mode(a['lidar'])
    wall_mask = a['wall_mask'].lower() == 'true'
    depth = '/masked/depth' if wall_mask else '/rgbd/depth_image'
    drive_only = a['drive_only'].lower() == 'true'
    servo = a['arm'] == 'servo' and not drive_only
    if a['arm'] not in ('cad', 'servo'):
        raise RuntimeError(f"arm must be cad or servo, not {a['arm']!r}")
    run_dir = os.path.expanduser(a['run_dir'] or f'/tmp/cac_runs/{a["variant"]}_{a["seed"]}')
    sys.path.insert(0, SCRIPTS)
    # the world's tag textures (gen_competition reads it at import) and the localizer
    os.environ['CAC_TAG_FAMILY'] = a['tag_family']
    os.environ['CAC_TAG_TOP'] = a['tag_top']
    os.environ['CAC_TAG_LAYOUT'] = a['tag_layout']
    # berm:= / arena:= for every node (arena_layout reads them); the sim world stays 9 x 5
    os.environ['CAC_BERM'] = a['berm']
    os.environ['CAC_ARENA'] = a['arena']
    import arena_variants as V      # noqa: E402
    lay = V.make_variant(a['variant'], int(a['seed']), run_dir)
    s, p = lay['start'], lay['pile']
    py = sys.executable
    sim_time = {'use_sim_time': True}
    out = [
        SetEnvironmentVariable('CAC_BERM', a['berm']),
        SetEnvironmentVariable('CAC_ARENA', a['arena']),
        SetEnvironmentVariable('CAC_TAG_TOP', a['tag_top']),
        SetEnvironmentVariable('CAC_TAG_LAYOUT', a['tag_layout']),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'sim.launch.py')),
            launch_arguments={'model': 'cac_bot', 'world_file': os.path.join(run_dir, 'world.sdf'),
                              'x': f'{s["world_x"]:.4f}', 'y': f'{s["world_y"]:.4f}',
                              'yaw': f'{s["yaw"]:.4f}', 'gui': a['gui'], 'route_markers': 'false',
                              'gate_stroke': '0.14', 'gate_jambs': 'false',
                              'arm': 'false' if drive_only else ('servo' if servo else 'true'),
                              'rear_camera': a['rear_camera']}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'rtabmap.launch.py')),
            launch_arguments={'viz': 'false', 'profile': a['rtabmap_profile'], 'lidar': 'true' if lidar == 'full' else 'false',
                              'odom_source': a['odom_source'],
                              'depth_topic': depth,
                              'database_path': os.path.join(run_dir, 'rtabmap.db')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'nav.launch.py')),
            launch_arguments={'model': 'cac_bot_servo' if servo else 'cac_bot', 'use_sim_time': 'true',
                              'yolo': a['yolo_layer'], 'boulder_fill': a['boulder_fill'],
                              'depth_topic': depth}.items()),
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'marker_localizer.py'),
                            '--ros-args', '-p', 'use_sim_time:=true',
                            '-p', f'tag_family:={a["tag_family"]}',
                            # the rear webcam: tags behind the rover on the outbound legs
                            '-p', 'extra_cameras:=' + ('/rear_cam/image|/rear_cam/camera_info'
                                                       if a['rear_camera'].lower() == 'true' else '')],
                     output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'crater_detector.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
        # stuck / tilt / localisation-jump watch; the mission reacts to /safety/status
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'safety_monitor.py'),
                            '--ros-args', '-p', 'use_sim_time:=true',
                            '-p', f'motion_source:={ {"off": "camera", "assist": "auto", "full": "scan"}[lidar]}',
                            '-p', f'depth_topic:={depth}'], output='screen'),
        # the line driven, in the map frame, for RViz (/trail)
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'trail_publisher.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
        # no sim time: a fixed band on a wall-clock timer (see arena_keepout.py)
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'arena_keepout.py')], output='screen'),
    ] + ([
        # the wall rule: every depth consumer reads /masked/depth (scripts/depth_wall_mask.py)
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'depth_wall_mask.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
    ] if wall_mask else []) + ([
        # half-seen boulders completed as discs for the planner (/boulder/grid). OFF by
        # default: 2026-12-21 suite r8 (servo) 0/4 hard maps done with it vs 2/4 without,
        # more 'no valid path' (discs correct to ~0.15 m, but they close marginal gaps)
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'boulder_fill.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
    ] if a['boulder_fill'].lower() == 'true' else []) + [
        TimerAction(period=8.0, actions=[ExecuteProcess(
            cmd=[py, os.path.join(SCRIPTS, 'spawn_cubes.py'), '--at', f'{p["world_x"]:.4f}', f'{p["world_y"]:.4f}',
                 '--cols', str(p['cols']), '--rows', str(p['rows']), '--layers', str(p['layers']),
                 '--benches', '1', '--pad', f'{p["world_x"] - 0.35:.4f}', f'{p["world_y"]:.4f}', '1.5', '0.9']
                # servo: a 0.33 m wide heap of 5 cm cubes (same density), 3 layers so it stands
                # 0.16 m for the pile finder. 32 cubes: 65 ran the sim at 0.13x real time
                # while the collector worked the pile (2026-12-20)
                + (['--size', '0.05', '--mass', '0.0375', '--cols', '6', '--rows', '3', '--layers', '3']
                   if servo else []),
            output='screen')]),
    ]
    if servo:
        from ament_index_python.packages import get_package_share_directory
        out += [
            # the arm's servo driver, as on the robot (backend gazebo); waits for /joint_states
            TimerAction(period=8.0, actions=[IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('bot_arm'),
                                                           'launch', 'arm.launch.py')),
                launch_arguments={'sim': 'true', 'gui': a['arm_gui']}.items())]),
        ]
    if a['record'].lower() == 'true':
        # the real rover's run log (run_logger.py -> run_report.py), to test those tools here
        out.append(ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'run_logger.py'), '--ros-args',
                                       '-p', 'use_sim_time:=true', '-p', f'run_dir:={run_dir}',
                                       '-p', 'image_topic:=/rgbd/image', '-p', 'frame_every:=5.0'],
                                  output='screen'))
    if a['mission'].lower() == 'true':
        out.append(TimerAction(period=float(a['mission_delay']), actions=[ExecuteProcess(
            cmd=[py, os.path.join(SCRIPTS, 'autonomous_mission.py'), '--cycles', a['cycles'],
                 '--scoops', a['scoops'], '--time-limit', a['time_limit']]
                + (['--drive-only', '--nose', a['nose']] if drive_only else [])
                + (['--arm', 'servo', '--curls', a['curls']] if servo else []),
            output='screen')]))
    if a['evaluate'].lower() == 'true':
        out.append(ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'evaluate_run.py'), '--run-dir', run_dir,
                                       '--time-limit', a['time_limit']], output='screen'))
    json.dump({k: v for k, v in a.items()}, open(os.path.join(run_dir, 'launch_args.json'), 'w'))
    return out


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        # keep a batch run off the network and off other sims
        SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST'),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        # whole camera frames over shared memory: see sim.launch.py
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                               os.path.normpath(os.path.join(HERE, '..', 'config', 'fastdds_large_images.xml'))),
        arg('variant', default_value='schematic', description='arena_variants.py preset'),
        arg('seed', default_value='1'),
        arg('run_dir', default_value='', description='default /tmp/cac_runs/<variant>_<seed>'),
        arg('gui', default_value='true'),
        arg('mission', default_value='true'),
        arg('mission_delay', default_value='25.0', description='s after launch; Nav2 and SLAM up first'),
        arg('evaluate', default_value='false'),
        arg('record', default_value='false', description='run_logger.py into run_dir (as on the rover)'),
        arg('cycles', default_value='2'),
        arg('boulder_fill', default_value='false',
            description='true: complete half-seen boulders as discs in the planner costmap (scripts/boulder_fill.py)'),
        arg('yolo_layer', default_value='false',
            description='true: Nav2 global costmap reads /yolo/grid (start the cac_yolo detector yourself)'),
        arg('drive_only', default_value='false',
            description='true: the real rover\'s arm-free mission (--drive-only) on a cac_bot '
                        'with no arm or gate in its URDF'),
        arg('arm', default_value='cad',
            description='cad: the lift-arm bucket; servo: the 4-servo arm robot (bot_arm)'),
        arg('arm_gui', default_value='false', description='arm:=servo: bot_arm slider panel'),
        arg('curls', default_value='3', description='arm:=servo: dig-curl-dump repeats per dig stop'),
        arg('nose', default_value='0.24', description='drive_only: m, base_footprint to the chassis front'),
        arg('scoops', default_value='2'),
        arg('time_limit', default_value='600'),
        arg('rtabmap_profile', default_value='pc'),
        arg('odom_source', default_value='wheel',
            description="wheel (EKF wheels + gyro) or mixed (+ visual odometry's speed); see rtabmap.launch.py"),
        arg('tag_family', default_value='aruco', description='aruco (DICT_4X4_50) or apriltag (tag36h11)'),
        arg('rear_camera', default_value='true',
            description='the rear webcam: the marker localizer also reads /rear_cam/image'),
        arg('tag_top', default_value='0.45', description='m, tag plate top above grade (<= 0.60)'),
        arg('tag_layout', default_value='wall',
            description='wall (west + north wall), west (tag 0 only), west2 (two on the west wall), '
                        'legacy (tag 1 on a stand: not allowed since 2026-12-21); gen_competition.TAG_LAYOUTS'),
        arg('lidar', default_value='assist',
            description='off: no lidar; assist: the camera slip check with the wall-masked lidar '
                        'as a backup (ignored when missing or stale); full: the old lidar setup '
                        '(true = full, false = off)'),
        arg('wall_mask', default_value='true',
            description='true: all depth goes through depth_wall_mask.py (nothing on or past a wall)'),
        arg('berm', default_value='1,4.25',
            description='X,Y m: berm target centre, X right and Y DOWN from the start zone top-left corner'),
        arg('arena', default_value='9,5', description='L,W m: arena length and width'),
        OpaqueFunction(function=launch_setup),
    ])
