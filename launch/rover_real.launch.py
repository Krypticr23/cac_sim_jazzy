#!/usr/bin/env python3
"""
REAL rover bring-up: RPLidar + motor bridge + mapping, optionally RealSense,
RTAB-Map and YOLO. Written for a Jetson Orin Nano (see README, "Jetson Orin
Nano"); runs the same on a laptop.

    # basic: level lidar, 2D slam_toolbox map, drive with teleop
    ros2 launch cac_sim rover_real.launch.py
    ros2 launch cac_sim rover_real.launch.py model:=cac_bot rviz:=true
    # ports default to the udev links /dev/rplidar and /dev/rover_mcu (scripts/laptop_setup.sh);
    # mcu_protocol:=drive (default) = the team's ESP32 sketch, :=cac = firmware/rover_base

    # the competition setup, the one the sim runs: RealSense + 17 deg tilted
    # lidar into RTAB-Map, wheel+gyro EKF, YOLO backup, Jetson-sized settings
    ros2 launch cac_sim rover_real.launch.py mapping:=rtabmap yolo:=true \\
        yolo_weights:=$HOME/cac_yolo/models/cac_yolo26n_v2.engine

    # second terminal, to drive (keyboard; i/j/l/, and k to stop):
    ros2 run teleop_twist_keyboard teleop_twist_keyboard

    # save the map when done (slam_toolbox; RTAB-Map keeps ~/.ros/rtabmap.db):
    ros2 run nav2_map_server map_saver_cli -f ~/arena_map

Starts
  rplidar_ros            the lidar driver, /scan in frame lidar_link
  rover_bridge.py        /cmd_vel -> motor controller over serial, /odom (+ TF odom->base_footprint
                         with slam_toolbox; with rtabmap the EKF publishes that TF)
  robot_state_publisher  the rover's frames from urdf/<model>.urdf.xacro (model:=rover|cac_bot)
  mapping:=slam_toolbox  online async 2D mapping: /map + TF map->odom (config/slam_toolbox_rover.yaml)
  mapping:=rtabmap       launch/rtabmap.launch.py with use_sim_time false, the RealSense
                         topics, lidar_input scan and profile (default jetson)
  realsense:=true        realsense2_camera, 640x480 @ 15 Hz colour + aligned depth + IMU
                         (default: true with rtabmap, false with slam_toolbox)
  yolo:=true             the cac_yolo detector (yolo_detector, default ~/cac_yolo/ros/yolo_detector.py)
                         --real, in yolo_python (a venv): confirmed boulders/craters/markers
                         -> /yolo/obstacles (local costmap) + /yolo/grid (global costmap)
  nav:=true              launch/nav.launch.py: Nav2 + STVL local costmap on the RealSense
                         (needs mapping:=rtabmap); goals with scripts/nav_goal.py --real
  rear_camera:=/dev/...  v4l2_camera on that USB webcam: /rear_cam/image_raw + camera_info,
                         frame rear_camera_optical_frame (cac_bot); the marker localizer reads it
                         for the start-zone tags behind the rover. Use the stable name
                         /dev/v4l/by-id/usb-...-video-index0 (ls /dev/v4l/by-id), not /dev/videoN:
                         the RealSense takes several /dev/video* and the numbers move.
                         rear_camera_info_url: file:///home/<user>/rear_cam.yaml from
                         camera_calibration (TESTING.md); empty = uncalibrated.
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
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler,
                            SetEnvironmentVariable)
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

CAM = '/camera/camera'    # realsense2_camera 4.5x: camera_namespace/camera_name


def large_images():
    # whole camera frames over shared memory; the file says why
    return SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE',
                                  os.path.join(get_package_share_directory('cac_sim'), 'config',
                                               'fastdds_large_images.xml'))


def include(path, args):
    # forwarding=False: the included launch sees only `args`, not this file's
    # arguments (rs_launch.py warns about every one it does not know). It does not
    # see this file's environment either, so large_images() again.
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
    if on('nav') and mapping != 'rtabmap':
        raise RuntimeError('nav:=true needs mapping:=rtabmap (map -> odom and /map)')
    lmode = lidar_mode(a['lidar'])
    lidar = lmode != 'off'                 # the driver runs
    if lmode != 'full' and mapping == 'slam_toolbox':
        raise RuntimeError('mapping:=slam_toolbox is lidar-only: needs lidar:=full')
    if lmode != 'full' and a['odom_source'] == 'icp':
        raise RuntimeError('odom_source:=icp needs lidar:=full: use wheel (encoders + gyro)')
    # the wall rule: every depth consumer reads the wall-masked depth (scripts/depth_wall_mask.py)
    masked = realsense and mapping == 'rtabmap' and on('wall_mask')
    depth_topic = '/masked/depth' if masked else CAM + '/aligned_depth_to_color/image_raw'

    import xacro
    model = a['model']
    if model not in DRIVE:
        raise RuntimeError(f'model:={model}: expected one of {sorted(DRIVE)}')
    wheel_r, track = DRIVE[model]       # the servo-arm robot: same wheels and track (BOT_URDF)
    if a['arm'].lower() not in ('false', 'true', 'servo'):
        raise RuntimeError(f"arm:={a['arm']}: expected false, servo or true")
    description = xacro.process_file(os.path.join(share, 'urdf', f'{model}.urdf.xacro'),
                                     mappings={'lidar_tilt_deg': tilt,
                                               'lidar_yaw_deg': a['lidar_yaw_deg'],
                                               # cac_bot only; empty = the sim's mast
                                               **({k: a[k] for k in MOUNT_ARGS} if model == 'cac_bot' else {}),
                                               'rear_camera': 'true' if a['rear_camera'] else 'false',
                                               }).toxml()
    out = [Node(package='rplidar_ros', executable='rplidar_composition', name='rplidar', output='screen',
             parameters=[{'serial_port': a['lidar_port'],
                          'serial_baudrate': int(a['lidar_baud']),
                          'frame_id': 'lidar_link',
                          # Only in Standard (360 points, fixed length). rplidar_ros 2.1.0 on an A2M12
                          # aborts with heap corruption if it compensates a denser mode (Sensitivity 4
                          # of 4 starts, Boost 4 of 6). Boost uncompensated: ~1180 points, stable, but
                          # the length changes every scan, which slam_toolbox may not accept.
                          'angle_compensate': a['lidar_scan_mode'] == 'Standard',
                          'scan_mode': a['lidar_scan_mode'],
                          'inverted': False}])] if lidar else []
    out += [
        Node(package='cac_sim', executable='rover_bridge.py', name='rover_bridge', output='screen',
             parameters=[{'port': a['mcu_port'],
                          'encoders': on('encoders'),
                          'enc_auto_drop': on('enc_auto_drop'),
                          'ticks_per_rev': float(a['ticks_per_rev']),
                          'ignore_encoders': a['ignore_encoders'],
                          'protocol': a['mcu_protocol'],
                          'pwm_limit': int(a['pwm_limit']),
                          'max_wheel_speed': float(a['max_wheel_speed']),
                          'track_scale': float(a['track_scale']),
                          'swap_sides': on('swap_sides'),
                          'invert_left': on('invert_left'),
                          'invert_right': on('invert_right'),
                          'wheel_radius': wheel_r,
                          'track': track,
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

    if a['rear_camera']:
        # the rear USB webcam: tags only (marker_localizer extra_cameras), no depth, not mapped.
        # 640x480 at 10 frames/s: the RealSense may share a USB 2 link with it.
        out.append(Node(package='v4l2_camera', executable='v4l2_camera_node', name='rear_camera',
                        namespace='rear_cam', output='screen',
                        parameters=[{'video_device': a['rear_camera'],
                                     'image_size': [640, 480],
                                     'time_per_frame': [1, 10],
                                     'camera_frame_id': 'rear_camera_optical_frame',
                                     'camera_info_url': a['rear_camera_info_url']}]))

    if realsense:
        # the D435i IMU has no orientation; RTAB-Map ignores IMU messages without one
        out.append(Node(package='imu_filter_madgwick', executable='imu_filter_madgwick_node',
                        name='imu_filter', output='screen',
                        parameters=[{'use_mag': False, 'world_frame': 'enu', 'publish_tf': False}],
                        remappings=[('imu/data_raw', CAM + '/imu'), ('imu/data', '/imu/data')]))

    if masked:
        # nothing on or past a wall reaches RTAB-Map, Nav2, the crater / pile finders or
        # the slip check; no depth at all until the tag anchor (see the script)
        out.append(ExecuteProcess(
            cmd=['python3', os.path.join(share, 'scripts', 'depth_wall_mask.py'), '--ros-args',
                 '-p', f'depth_topic:={CAM}/aligned_depth_to_color/image_raw',
                 '-p', f'camera_info_topic:={CAM}/color/camera_info',
                 '-p', f'margin:={a["wall_margin"]}'],
            name='depth_wall_mask', output='screen'))

    if mapping == 'slam_toolbox':
        out += slam_toolbox([os.path.join(share, 'config', 'slam_toolbox_rover.yaml')])
    elif mapping == 'rtabmap':
        out.append(include(os.path.join(share, 'launch', 'rtabmap.launch.py'), {
                'use_sim_time': 'false',
                'profile': a['profile'],
                'viz': 'false',
                'lidar': 'true' if lmode == 'full' else 'false',     # assist: not in the map
                'lidar_input': 'scan',
                'lidar_range_max': a['lidar_range_max'],
                'database_path': a['database_path'],
                'rgb_topic': CAM + '/color/image_raw',
                'depth_topic': depth_topic,
                'camera_info_topic': CAM + '/color/camera_info',
                'imu_topic': '/imu/data',          # imu_filter_madgwick below: with orientation
                # a level scan's useful points are close; the tilted one drops its own bucket
                'icp_range_min': '0.3' if float(tilt) == 0 else '1.2',
                'icp_ratio': '0.1' if float(tilt) == 0 else '0.2',
                # a level scan maps well next to depth; the tilted one's ground line does not
                'grid_sensor': '2' if float(tilt) == 0 else '1',
                'wheel_odom_topic': '/odom',
                'odom_source': a['odom_source'],
                'scan_topic': '/scan',
            }))

    if on('nav'):
        # the servo-arm robot drives with its arm tucked inside a slightly wider box
        # (nav.launch.py MODEL_OVERRIDES['cac_bot_servo'])
        nav_model = 'cac_bot_servo' if model == 'cac_bot' and a['arm'] == 'servo' else model
        out.append(include(os.path.join(share, 'launch', 'nav.launch.py'), {
            'use_sim_time': 'false',
            'profile': a['profile'],
            'model': nav_model,
            'depth_topic': depth_topic,
            'depth_info_topic': CAM + '/aligned_depth_to_color/camera_info',
            'rgb_topic': CAM + '/color/image_raw',
            'odom_topic': {'wheel': '/odometry/filtered', 'mixed': '/odometry/filtered', 'icp': '/odom_icp',
                           'visual': '/odom_visual'}[a['odom_source']],
            'yolo': 'true' if on('yolo') else 'false',
            'body': a['body'],
        }))

    if on('yolo'):
        det = os.path.expanduser(a['yolo_detector'])
        if not os.path.isfile(det):
            raise RuntimeError(f'yolo:=true: no detector at {det} (clone cac_yolo there or pass yolo_detector:=)')
        cmd = [os.path.expanduser(a['yolo_python']), det, '--real',
               '--conf', a['yolo_conf'], '--max-rate', a['yolo_rate']]
        if a['yolo_weights']:
            cmd += ['--weights', os.path.expanduser(a['yolo_weights'])]
        out.append(ExecuteProcess(cmd=cmd, name='yolo_detector', output='screen'))

    # onboard energy log (rulebook), tegrastats -> CSV + Wh; auto = on when tegrastats exists
    import shutil
    if a['power_log'] == 'true' or (a['power_log'] == 'auto' and shutil.which('tegrastats')):
        cmd = ['python3', os.path.join(share, 'scripts', 'jetson_power_log.py')]
        if a.get('power_out'):
            cmd += ['--out', a['power_out']]
        out.append(ExecuteProcess(cmd=cmd, name='jetson_power_log', output='screen'))

    if on('rviz'):
        out.append(Node(package='rviz2', executable='rviz2', output='screen',
                        arguments=['-d', os.path.join(share, 'config',
                                                      'rover_nav.rviz' if on('nav') else 'rover_real.rviz')]))
    return out


# Wheel radius and track (wheel centre to centre), m, per urdf/<model>.urdf.xacro;
# rover_bridge.py turns /cmd_vel into wheel speeds and ticks into odometry with them.
# measured sensor mounts, urdf/cac_bot.urdf.xacro (empty = the sim's mast)
MOUNT_ARGS = ('camera_height', 'camera_pitch_deg', 'lidar_height', 'arm',
              'rear_camera_x', 'rear_camera_y', 'rear_camera_height', 'rear_camera_pitch_deg')

DRIVE = {
    'rover': (0.16, 0.74),
    'cac_bot': (0.0845, 0.4264),
}


def generate_launch_description():
    arg = DeclareLaunchArgument
    return LaunchDescription([
        large_images(),
        arg('model', default_value='rover', description="urdf/<model>.urdf.xacro: 'rover' or 'cac_bot'"),
        arg('lidar', default_value='full',
            description='full (true): the lidar into RTAB-Map / slam_toolbox / icp, for bring-up; '
                        'assist: driver only, /scan for the safety monitor backup, not in the map; '
                        'off (false): no RPLidar. The 2027 wall rule: rover_autonomy uses assist'),
        arg('wall_mask', default_value='true',
            description='mapping:=rtabmap: all depth through scripts/depth_wall_mask.py '
                        '(nothing on or past a wall; nothing before the tag anchor)'),
        arg('wall_margin', default_value='0.30',
            description='m inside the wall line also blanked; covers the tag anchor\'s error (0.15 let wall cells through in the sim)'),
        arg('lidar_port', default_value='/dev/rplidar', description='udev link from the setup scripts; else /dev/ttyUSB0'),
        arg('lidar_baud', default_value='256000', description='A2M12; see above for others'),
        arg('lidar_scan_mode', default_value='Standard', description='Standard, Boost or Sensitivity'),
        arg('mcu_port', default_value='/dev/rover_mcu',
            description='udev link from scripts/laptop_setup.sh; else /dev/serial/by-id/...'),
        arg('mcu_protocol', default_value='drive',
            description="cac: firmware/rover_base (V/S/E); drive: the team's ESP32 sketch (HELLO/DRIVE/STOP)"),
        arg('swap_sides', default_value='true', description="MCU 'left' drives the right wheels (turns reversed)"),
        arg('invert_left', default_value='true', description='left wheels run backwards when told forwards'),
        arg('invert_right', default_value='true', description='right wheels run backwards when told forwards'),
        arg('pwm_limit', default_value='80', description='mcu_protocol:=drive: max |pwm| sent, of 255'),
        arg('max_wheel_speed', default_value='0.419',
            description='mcu_protocol:=drive: wheel m/s at pwm 255 (50 rpm x 0.160 m wheel; measure it)'),
        arg('track_scale', default_value='1.0',
            description='effective skid-steer track / wheel track; calibrate.py spin measures it'),
        arg('body', default_value='0.25,-0.33,0.30,-0.30',
            description="the real robot's OUTER outline, 'front,rear,left,right' m from base_footprint "
                        "(the wheel centre; rear and right negative), wheels, battery box and arm "
                        "bracket included: Nav2's footprint. Default: estimated from photos "
                        "2026-12-21, rounded UP: front = the chute end (flaps at the back), battery "
                        "box on the left, arm bracket front-right; frame 0.40 x 0.30, axles ~0.03 m "
                        "ahead of its centre. Tape-measure it"),
        arg('encoders', default_value='true',
            description='false: odometry dead-reckoned from commands. mcu_protocol:=drive uses the v2 '
                        "board's ENC lines while they arrive and dead-reckons without them"),
        arg('ignore_encoders', default_value='FL',
            description="broken encoders left out of their side's mean, e.g. FL; empty = use all four"),
        arg('enc_auto_drop', default_value='true',
            description='drop a wheel encoder that keeps counting well under its same-side partner '
                        '(logged as "ENC .. DROPPED", shown in /rover/status)'),
        arg('ticks_per_rev', default_value='1440',
            description='encoder counts per WHEEL turn as the board sends them (v2: x4 quadrature, '
                        'so 4 x encoder lines x gearbox ratio); measure: calibrate.py drive'),
        arg('mapping', default_value='slam_toolbox', description='slam_toolbox, rtabmap or none'),
        arg('lidar_yaw_deg', default_value='0',
            description='lidar yaw on the mast; 180 if forward driving shows up as backward ICP odometry'),
        arg('lidar_tilt_deg', default_value='',
            description='lidar pitch, deg down; empty = 0 for slam_toolbox, 17 for rtabmap'),
        arg('camera_height', default_value='', description='cac_bot: camera above ground, m (empty: sim 0.60)'),
        arg('camera_pitch_deg', default_value='', description='cac_bot: camera pitch, deg down (empty: sim 15)'),
        arg('lidar_height', default_value='', description='cac_bot: lidar above ground, m (empty: sim 0.70)'),
        arg('rear_camera', default_value='',
            description='rear USB webcam device (/dev/v4l/by-id/...-video-index0); empty = none'),
        arg('rear_camera_info_url', default_value='',
            description='file:///.../rear_cam.yaml from camera_calibration; empty = uncalibrated'),
        arg('rear_camera_x', default_value='', description='cac_bot: rear webcam lens, base x m (empty: -0.204, back face)'),
        arg('rear_camera_y', default_value='', description='cac_bot: rear webcam lens, base y m, left + (empty: 0)'),
        arg('rear_camera_height', default_value='', description='cac_bot: rear webcam above ground, m (empty: 0.45)'),
        arg('rear_camera_pitch_deg', default_value='', description='cac_bot: rear webcam pitch, deg down (empty: 5)'),
        arg('arm', default_value='false',
            description='cac_bot: false = chassis and sensors only; servo = the 4-servo arm '
                        '(BOT_URDF, bot_arm drives it: its joints come from servo_driver on '
                        '/joint_states); true = the old CAD loader arm and gate'),
        arg('realsense', default_value='', description='empty = on with rtabmap, off otherwise'),
        arg('profile', default_value='jetson', description="RTAB-Map settings: 'jetson' or 'pc'"),
        arg('lidar_range_max', default_value='0.0', description='RTAB-Map lidar range cap, m; the wall rule'),
        arg('database_path', default_value='~/.ros/rtabmap.db'),
        arg('odom_source', default_value='wheel',
            description='rtabmap odometry: wheel (EKF wheel+gyro), mixed (that plus visual speed), icp (lidar; best without encoders) or visual'),
        arg('nav', default_value='false', description='Nav2 + STVL (needs mapping:=rtabmap)'),
        arg('yolo', default_value='false'),
        arg('yolo_python', default_value='~/cac_ws/yolo_venv/bin/python',
            description='python with ultralytics (and ROS via --system-site-packages)'),
        arg('yolo_detector', default_value='~/cac_yolo/ros/yolo_detector.py',
            description='the cac_yolo detector node (publishes /yolo/obstacles + /yolo/grid for Nav2)'),
        arg('yolo_weights', default_value='',
            description='.engine (TensorRT, exported on the Jetson; much faster there) or .pt; '
                        'empty = the detector default, cac_yolo models/cac_yolo26n_v2.pt'),
        arg('yolo_conf', default_value='0.35'),
        arg('yolo_rate', default_value='8', description='max YOLO frames/s'),
        arg('power_out', default_value='', description='energy CSV path (default ~/cac_runs/power_<time>.csv)'),
        arg('power_log', default_value='auto',
            description='auto (on a Jetson) | true | false: scripts/jetson_power_log.py -> ~/cac_runs/power_*.csv'),
        arg('rviz', default_value='false'),
        OpaqueFunction(function=launch_setup),
    ])
