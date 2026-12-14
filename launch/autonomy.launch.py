#!/usr/bin/env python3
"""
FULL AUTONOMY on an arena variation: world, rover, SLAM, Nav2, localisation,
crater detection, the dig pile and the sensor-only mission, in one launch.

    ros2 launch cac_sim autonomy.launch.py                         # rulebook schematic
    ros2 launch cac_sim autonomy.launch.py variant:=random seed:=3
    ros2 launch cac_sim autonomy.launch.py variant:=slalom seed:=2 gui:=false evaluate:=true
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


def launch_setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in
         ('variant', 'seed', 'run_dir', 'gui', 'mission', 'mission_delay', 'evaluate', 'cycles',
          'scoops', 'time_limit', 'rtabmap_profile', 'tag_family')}
    run_dir = os.path.expanduser(a['run_dir'] or f'/tmp/cac_runs/{a["variant"]}_{a["seed"]}')
    sys.path.insert(0, SCRIPTS)
    # the world's tag textures (gen_competition reads it at import) and the localizer
    os.environ['CAC_TAG_FAMILY'] = a['tag_family']
    import arena_variants as V      # noqa: E402
    lay = V.make_variant(a['variant'], int(a['seed']), run_dir)
    s, p = lay['start'], lay['pile']
    py = sys.executable
    sim_time = {'use_sim_time': True}
    out = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'sim.launch.py')),
            launch_arguments={'model': 'cac_bot', 'world_file': os.path.join(run_dir, 'world.sdf'),
                              'x': f'{s["world_x"]:.4f}', 'y': f'{s["world_y"]:.4f}',
                              'yaw': f'{s["yaw"]:.4f}', 'gui': a['gui'], 'route_markers': 'false',
                              'gate_stroke': '0.14', 'gate_jambs': 'false'}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'rtabmap.launch.py')),
            launch_arguments={'viz': 'false', 'profile': a['rtabmap_profile'],
                              'database_path': os.path.join(run_dir, 'rtabmap.db')}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'nav.launch.py')),
            launch_arguments={'model': 'cac_bot', 'use_sim_time': 'true'}.items()),
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'marker_localizer.py'),
                            '--ros-args', '-p', 'use_sim_time:=true',
                            '-p', f'tag_family:={a["tag_family"]}'], output='screen'),
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'crater_detector.py'),
                            '--ros-args', '-p', 'use_sim_time:=true'], output='screen'),
        # no sim time: a fixed band on a wall-clock timer (see arena_keepout.py)
        ExecuteProcess(cmd=[py, os.path.join(SCRIPTS, 'arena_keepout.py')], output='screen'),
        TimerAction(period=8.0, actions=[ExecuteProcess(
            cmd=[py, os.path.join(SCRIPTS, 'spawn_cubes.py'), '--at', f'{p["world_x"]:.4f}', f'{p["world_y"]:.4f}',
                 '--cols', str(p['cols']), '--rows', str(p['rows']), '--layers', str(p['layers']),
                 '--benches', '1', '--pad', f'{p["world_x"] - 0.35:.4f}', f'{p["world_y"]:.4f}', '1.5', '0.9'],
            output='screen')]),
    ]
    if a['mission'].lower() == 'true':
        out.append(TimerAction(period=float(a['mission_delay']), actions=[ExecuteProcess(
            cmd=[py, os.path.join(SCRIPTS, 'autonomous_mission.py'), '--cycles', a['cycles'],
                 '--scoops', a['scoops'], '--time-limit', a['time_limit']],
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
        arg('cycles', default_value='2'),
        arg('scoops', default_value='2'),
        arg('time_limit', default_value='600'),
        arg('rtabmap_profile', default_value='pc'),
        arg('tag_family', default_value='aruco', description='aruco (DICT_4X4_50) or apriltag (tag36h11)'),
        OpaqueFunction(function=launch_setup),
    ])
