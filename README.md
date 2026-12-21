# cac_sim

A Gazebo simulation of a rover for the **Caterpillar Autonomy Challenge 2026**, built on
**ROS 2 Jazzy + Gazebo Harmonic (Ubuntu 24.04)**. The real-rover side (motor bridge, mapping,
YOLO) also runs on **ROS 2 Humble on a Jetson Orin Nano**, see [below](#jetson-orin-nano).

The rover drives out of the starting zone, crosses the obstacle field, digs material in the
excavation zone, carries it in an onboard hopper, reverses onto the berm target and unloads it
there, twice. While it does that, RTAB-Map builds an obstacle map from an Intel RealSense depth
camera and a tilted 2D RPLidar. A YOLO detector on the camera can add obstacles to that map
as a backup.

> **Status, honestly.** The dig-carry-unload mission works end to end. Mapping finds most of the
> obstacles but the rover's position estimate is still about 0.25 m off. The mission steers on
> simulator ground truth, not on the map, so it is an **evaluation harness, not yet autonomy**.
> Details and numbers are in [What has been done](#what-has-been-done).

---

## Contents

- [The rover](#the-rover)
- [What has been done](#what-has-been-done)
- [Prerequisites](#prerequisites)
- [Install and build](#install-and-build)
- [Running it](#running-it)
- [Real rover: drive and map with the RPLidar](#real-rover-drive-and-map-with-the-rplidar)
- [Bench tests without the rover](#bench-tests-without-the-rover)
- [Jetson Orin Nano](#jetson-orin-nano)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)

---

## The rover

| Part | In the model (`urdf/rover.urdf.xacro`) |
|---|---|
| Chassis | 1.10 x 0.60 x 0.50 m box of 20x20 aluminium extrusion, 0.10 m ground clearance, four-wheel skid steer (wheel radius 0.16 m) |
| Hopper | Upper triangle of the frame, split on the side diagonal (top-front to bottom-rear). Sloped floor runs to a rear gate hinged at the top |
| Electronics bay | Lower triangle, under the hopper floor |
| Arm | 1-DOF loader pivoting low on the front posts, bucket welded to the arm (no wrist joint). The rover drives the level bucket into the pile, and lifting the arm past vertical turns the bucket over and pours it into the hopper |
| RealSense | D455-class RGB-D, 848x480, 87 deg FOV, 0.80 m up on a mast at the front-left corner |
| RPLidar | 2D, A2-class (360 deg, 800 samples, 10 Hz, 0.15-12 m) on top of the same mast, **0.90 m up, pitched 17 deg down** |
| IMU | Gyro and accelerometer, no magnetometer |

Why the lidar is tilted: a level 2D scan at 0.30 m passed over the rocks and mostly saw the rover
itself. The rulebook also forbids using the arena walls for mapping. Tilted down, the scan line
meets the ground about 2.9 m ahead, so rocks show up as bumps in the line and dips show as gaps.

---

## What has been done

### 1. A replica of the competition arena

`scripts/arena_layout.py` holds the **2027** rulebook's arena diagram in arena coordinates: a
9 x 5 m arena with the starting zone top-left, the construction zone bottom-left (2 x 1.5 m, with
the 1.25 x 0.9 m berm target), the obstacle zone across the middle and the 1.5 m excavation strip
at the far east end, plus the craters and the boulders. So every cycle crosses the obstacle field
twice. The diagram's drawing and its printed dimensions disagree; the module follows the print and
says where. `scripts/gen_competition.py` turns that into
`worlds/competition.sdf` and a matching heightmap. `--seed N` draws a new random obstacle
layout.

The world deliberately has **no walls**. The rules forbid using them for navigation, so
leaving them out makes sure nothing here can depend on them.

### 2. A full dig, carry and unload mission

`scripts/competition_mission.py` runs the whole cycle. The layout is chosen so that each cycle
is one straight line: the dig lane and the berm sit on the same x. The rover digs facing
south, so its rear gate already points at the berm. Each cycle it:

1. drives forward to the near face of the pile (re-measured before every scoop),
2. drives the bucket into the pile, then swings the arm up and over the top, which tips the fixed bucket into the hopper,
3. reverses straight up the lane, stopping short of material already on the berm,
4. opens the gate and creeps forward in 8 cm steps until the hopper is empty.

One cycle's unload fills a 0.6 m wide strip of the 1.5 m target, about 31 cubes at most. So the
second cycle reverses into a strip 0.45 m to the west (`--unload-strips 0,-0.45`). It shifts
sideways during the 2.5 m reverse. East would pass 2 cm from a boulder.

It turns only once, on the way in, because turning in place is this chassis's weakest move. It
pivots about a point 0.30 m ahead of its origin, and the mission steers that point. Two cycles is
the default. At the end it prints the volume in the target and the rulebook's
volume-per-minute-per-kg score.

Result: 18-29 cubes carried per cycle and **30-35 cubes (0.10 m each) inside the berm target in
about 2.9 sim-minutes**. Run 14, with the two strips: 35 cubes, score 235.

The drive in follows a curvature-limited path that runs past its end for the look-ahead. It
arrives on the dig lane about 13 deg off heading under full load, and 5 deg in drive-only trials,
where it used to be 23-36 deg off.

### 3. Mapping with the RealSense and the tilted lidar

`launch/rtabmap.launch.py` runs:

- **robot_localization EKF**: wheel odometry for speed, **gyro alone for heading**. The wheels
  of a skid steer over-report turning by about 3.6x. When their turn rate was fused, the
  heading ended a mission 76 deg wrong. With gyro-only heading it stays within about 1 deg.
- **RTAB-Map**: links between map nodes are matched visually from the camera. The occupancy grid is
  built from **both** sensors: RealSense depth for the near field, the lidar line for 2.9 m and
  beyond. Ground and obstacles are told apart by surface direction, not by height, so a
  pitching chassis does not turn the floor into obstacles.

Scored against the true boulder positions on the same recorded run:

| Map built from | Boulders found (of 9) | False obstacle cells in the arena |
|---|---|---|
| Lidar only | 4 | 18 |
| RealSense only | 8 | 8 |
| **Both (the default)** | **8** | **8** |

Two loop-closure settings stop the map from jumping:
- **No loop closures against the last 30 nodes** (`Mem/STMSize 30`, about 15 s). A closure
  between nodes 11 apart once put two views 1.1 m apart at the same spot. The position error
  jumped to 0.9 m and never came back.
- **No proximity links** (`RGBD/ProximityBySpace false`). One matched the dig face across two
  cycles, after the bucket had cut that face 0.46 m back. The worst error fell from 0.62 to
  0.45 m.

The two grid bugs this fixed:
- **The rover's own bucket.** Folded up in travel pose, it sat just outside the box RTAB-Map uses
  to ignore the rover, and left a trail of false obstacles along the whole path.
- **Height-based ground detection.** It turned the whole floor into obstacles whenever the
  chassis pitched about 4 deg.

### 4. YOLO as a backup obstacle detector

`scripts/yolo_obstacles.py` runs YOLO on the RealSense image. It reads the depth under each box,
places the detection in the map frame through TF, merges repeat sightings, and publishes the
confirmed obstacles to RViz.

Off-the-shelf YOLO-World does **not** recognise the simulator's rocks, which are smooth grey
spheres. So `scripts/yolo_dataset.py` generates training images automatically. A free-flying
copy of the RealSense is moved around a separate headless world. Every boulder's true position is
projected into each image and checked against the depth image, which correctly handles rocks
that are half-buried, partly off-frame or hidden behind others. The cube pile is included so the
model learns that cubes are not rocks. A 700-image set produced 10,513 rock boxes.

A YOLOv8s fine-tuned on 967 of these images, with cube-heavy negatives, scores precision 0.98,
recall 0.94 and mAP50 0.97 on 163 held-out images. In a full mission run it confirmed **8 of the
8 boulders that come into view**, with one false alarm: the dig pile, at 3 sightings. Sightings
are merged within 0.5 m, and an obstacle counts once it has 5. The weights are not in the repo.
They are sim-only and will not transfer to real rocks: train the real model on real images.
`--weights` accepts any YOLO model, including a TensorRT `.engine`.

### 5. Speed

Physics is solved on a single CPU core, and the cube contacts dominate. Rendering already runs
on the GPU. The competition world uses a **2 ms physics step**, which roughly doubles the
real-time factor (0.44 to about 0.8 with the cubes spawned) with no visible change in digging,
pouring or driving.

### 6. The servo-arm robot (`arm:=servo`) and full autonomy

The rebuilt robot (BOT_URDF, 2026-12-20): cac_bot with a **4-servo arm** (`arm_yaw`,
`arm_shoulder`, `arm_elbow`, `arm_wrist`, 270° PWM servos) on the front-right corner. The arm
package is `bot_arm` (`~/cac_ws/src/bot_arm`; its README has the poses, zeroing and the
collision check). In Gazebo the same `servo_driver.py` runs with backend `gazebo`.

```bash
# the arm alone in the competition world; runs scripts/servo_dig_demo.py (demo:=false: robot only)
ros2 launch cac_sim servo_arm_sim.launch.py
# the whole mission with the arm: localise on the tags, find the pile, dig, carry, unload
ros2 launch cac_sim autonomy.launch.py arm:=servo variant:=slalom seed:=2 gui:=false evaluate:=true
#   curls:=3 (dig-curl-dump repeats per stop)   arm_gui:=true (bot_arm sliders)
# a batch: each run in its own Gazebo partition / ROS domain; table at the end
python3 scripts/run_autonomy_suite.py --presets slalom dense --seeds 1 2 --out /tmp/suite arm:=servo
```

**The mission** (`autonomous_mission.py --arm servo`) drives with the arm **tucked** (inside the
chassis width; Nav2 footprint `cac_bot_servo`, +0.44/−0.24 m, ±0.28 m). At the pile it
digs with the collector floor 15 mm under grade, curls, raises and dumps over the shoulder
into the hopper, three times per stop (`curls`), each pushing 0.05 m deeper. Everything is
physics, nothing is scripted: the pile is 32 cubes of 5 cm (the 9 cm collector cannot take the
10 cm ones). It reads no ground truth and no `layout.json`.

**Arena variants** (`scripts/arena_variants.py --list`): `schematic`, `random`, `dense`, `slalom`,
`crater_route`, `exc_rocks`, `open`, plus the stress presets `oversize` and `crowded`. Every
draw must pass two checks or it is redrawn: a disc of the rover's half-width can reach the
excavation and construction zones, and so can the rover's **box** (0.75 x 0.56 m) turning
no tighter than 0.40 m with 0.10 m to spare (`drivable()`, Reeds-Shepp moves). For scale:
slalom 2 clears 0.20 m, slalom 1 0.15 m, dense 2 0.10 m.

**Fixes from the servo test suites (2026-12-20/21),** each checked against ground truth or by
replaying the recorded RTAB-Map databases:

| Problem | Cause | Fix |
|---|---|---|
| Map jumps of 0.97 m and 3.07 m | false loop closures: odometry links trusted to ±3 cm let a 3 m error spread over 134 links pass `RGBD/OptimizeMaxError` | `odom_linear_variance` 1e-3 → 1e-4 (`rtabmap.launch.py`); replayed: both false closures rejected, true ones kept; 0 jumps in the next 6 runs |
| Slalom 2 stuck at the first row | false obstacles 3.4–4 m out (noisy far ground in the depth image) closed the corridor | `Grid/NoiseFilteringRadius` 0.1 m, `MinNeighbors` 8: false cells 210 → 17, every boulder kept (slalom 1 99 → 20, dense 2 51 → 42, random 2 70 → 58) |
| Boxed in at the pile after a dig | the crater detector marked false craters while the rover stood pitched into the pile | the mission pauses the crater detector (`/crater/pause`) with RTAB-Map for each dig |
| Berm approach "blocked" | spots only tried further east, into the boulders; 0.12 m margin | spots west, east and up to 0.4 m off the lane, 0.06 m margin for that goal |
| Carry into dead ends | the planner crossed unmapped ground | carry plans over mapped ground first (`allow_unknown` off), then falls back |
| Look-out stalls ended runs | RPP "collision ahead" 0.3 m short of the spot | two tries of 75 s, 0.45 m counts as arrived; RPP look-ahead 1.0 s for this robot |

`scripts/boulder_fill.py` (draws discs behind half-seen boulders) is **off** by default
(`boulder_fill:=true`): its discs were accurate, but they closed marginal gaps (hard maps 0/4
done with it, 2/4 without).

Latest slalom runs (r12): slalom 1 done, 12 cubes on the berm in 619 s; slalom 2 unloaded
14 cubes but ran past 600 s. See Known limitations.

---

## Prerequisites

| | Version used |
|---|---|
| OS | Ubuntu 24.04 |
| ROS 2 | Jazzy |
| Gazebo | Harmonic (gz-sim 8, the ROS-vendored packages) |
| slam_toolbox, rplidar_ros, realsense2_camera | real rover only, see [below](#real-rover-drive-and-map-with-the-rplidar) |
| Python | 3.12 (system), numpy 1.26, OpenCV 4.6 |
| GPU | Optional, but needed for usable camera and lidar rendering speed and for YOLO. Tested on an RTX 4050 |

ROS packages:

```bash
sudo apt install \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge ros-jazzy-ros-gz-image \
  ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-robot-localization \
  ros-jazzy-rtabmap-ros ros-jazzy-aruco-msgs ros-jazzy-cv-bridge \
  python3-opencv python3-numpy python3-yaml python3-colcon-common-extensions
```

**Laptop GPUs (NVIDIA Optimus):** to render on the NVIDIA card rather than the integrated
one, export these in every shell that runs Gazebo or RViz (for example from `~/.bashrc`):

```bash
export __NV_PRIME_RENDER_OFFLOAD=1
export __GLX_VENDOR_LIBRARY_NAME=nvidia
```

**Optional, for YOLO only:** a separate Python environment, so PyTorch does not touch the system
Python. numpy has to stay below 2, or `cv_bridge` breaks:

```bash
python3 -m venv --system-site-packages ~/cac_ws/yolo_venv
~/cac_ws/yolo_venv/bin/pip install "numpy<2" ultralytics
mkdir -p ~/cac_ws/yolo_models   # weights download here on first use
```

---

## Install and build

```bash
mkdir -p ~/cac_ws/src && cd ~/cac_ws/src
git clone <this repo> cac_sim
cd ~/cac_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

**Recommended in every shell:** keep ROS and Gazebo traffic on this machine. Otherwise a Wi-Fi
reconnect mid-run cuts the mission off from the simulator, and it freezes silently.

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1
```

The world and heightmap are already generated. To rebuild them, for example with a new random
obstacle layout, run `python3 scripts/gen_competition.py [--seed N]` and then build again.

---

## Running it

Each block goes in its own terminal, after `source ~/cac_ws/install/setup.bash` and the two
exports above. Run the Python scripts from the repo directory, because they import each other.

**1. Simulator** (Gazebo GUI opens; add `gui:=false` to run headless)

```bash
ros2 launch cac_sim sim.launch.py model:=cac_bot world:=competition x:=-3.5 y:=1.5 yaw:=0 \
    route_markers:=false gate_stroke:=0.14 gate_jambs:=false
```

> The arena is the 2027 layout; the spawn is the middle of the starting zone. `gate_stroke:=0.14
> gate_jambs:=false` is the what-if gate: the CAD gate as drawn lets no cubes out (see the front
> gate notes in `urdf/cac_bot.urdf.xacro`).

**2. The material to dig** (18 cubes on a pad in the excavation zone, wait for "confirmed in world: 18")

```bash
cd ~/cac_ws/src/cac_sim
python3 scripts/spawn_cubes.py --at 3.8 0.65 --cols 4 --rows 3 --benches 1 --pad 3.45 0.65 1.5 0.9
```

**3. Mapping** (EKF + RTAB-Map with RealSense + lidar; opens `rtabmap_viz`)

```bash
ros2 launch cac_sim rtabmap.launch.py
#   viz:=false                 no rtabmap_viz window
#   lidar:=false               RealSense only
#   odom_source:=visual|icp    alternative odometry sources (wheel+gyro EKF is the default)
```

**4. The mission** (start zone -> excavation -> construction zone; prints the berm score at the end)

```bash
python3 scripts/competition_mission.py --scoops 1 --cycles 1   # one scoop, one trip (~2.2 sim min)
python3 scripts/competition_mission.py --scoops 4 --cycles 2   # full autonomy (2nd cycle untested on 2027)
```

**5. Optional: YOLO and an RViz view of everything**

```bash
~/cac_ws/yolo_venv/bin/python scripts/yolo_obstacles.py --log /tmp/yolo.csv
#   --weights path/to/model.pt   your own detector (default: YOLO-World, prompted for rocks)
rviz2 -d config/mapping.rviz --ros-args -p use_sim_time:=true
```

RViz shows the RTAB-Map grid, the tilted lidar points, the robot, YOLO's obstacles and its
annotated camera image.

**Generating YOLO training images.** Use a second simulator in its own Gazebo partition and ROS
domain, so it cannot interfere with a running mission:

```bash
export GZ_PARTITION=yolo ROS_DOMAIN_ID=45
gz sim -s -r ~/cac_ws/install/cac_sim/share/cac_sim/worlds/competition.sdf &
ros2 run ros_gz_bridge parameter_bridge /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock &
ros2 run ros_gz_image image_bridge /datacam/image /datacam/depth_image &
python3 scripts/spawn_cubes.py --at 3.2 -1.4 --cols 5 --rows 3 --benches 3 --yaw -1.5708 --pad 2.2 -1.4 3.4 1.6
python3 scripts/yolo_dataset.py --out ~/cac_ws/yolo_data --n 700 --extra 30
# then, for example:
~/cac_ws/yolo_venv/bin/yolo detect train data=~/cac_ws/yolo_data/data.yaml model=yolov8n.pt epochs=50
```

**Stopping:** Ctrl-C each terminal. If Gazebo outlives its launch, kill it by its exact process
ID. `pkill -f` is unreliable here and can match your own shell.

---

## Real rover: drive and map with the RPLidar

Bring-up for the physical rover: drive it by keyboard and build a map. `rover_real.launch.py`
has two mapping modes:

- `mapping:=slam_toolbox` (default): level RPLidar into 2D slam_toolbox, for first bring-up.
- `mapping:=rtabmap`: **the competition setup the sim runs.** RealSense plus the 17 deg tilted
  RPLidar into RTAB-Map, with a wheel+gyro EKF (the gyro is the RealSense IMU's) and optional
  YOLO. See [Jetson Orin Nano](#jetson-orin-nano).

```
 keyboard / nav  --/cmd_vel-->  rover_bridge.py  --USB serial-->  ESP32 (rover_base.ino)  -->  2 x Cytron MDD10A
                                      |   <-- "E <ticks> <ticks>" encoders ---|
                                      +--> /odom, TF odom->base_footprint
 RPLidar  --> rplidar_ros --> /scan --> slam_toolbox --> /map, TF map->odom
```

**1. Firmware.** Open `firmware/rover_base/rover_base.ino` in the Arduino IDE with
the esp32 board package (core 2.x or 3.x). It targets a classic ESP32 and two Cytron
MDD10As, four motors with one motor per channel; every motor on a side gets that
side's command. The default pins are meant for a WEMOS D1 R32, which is unconfirmed,
and `MOTORS[]` assumes driver 1 is left and driver 2 is right:

| Signal | Channel 1 | Channel 2 |
|---|---|---|
| Driver 1 PWM | GPIO 25 | GPIO 27 |
| Driver 1 DIR | GPIO 26 | GPIO 13 |
| Driver 2 PWM | GPIO 16 | GPIO 23 |
| Driver 2 DIR | GPIO 17 | GPIO 4 |

Encoders, one per side, left A/B GPIO 18/19, right A/B GPIO 21/22. Reserved, no code
yet: RC receiver iBUS on GPIO 14, and GPIO 34, 35, 36, 39 for the current and voltage
sensors (ESP32 ADC limit 3.3 V).

Encoder signals must be 3.3 V at the pin: ESP32 inputs are not 5 V tolerant. Tie
the grounds together and put 10 k pull-downs on all four PWM lines. Set `TICKS_PER_REV`,
`MAX_SPEED_MPS` and `HAVE_ENCODERS` for your hardware, then upload it. `HAVE_ENCODERS` ships at 0, open loop. `MAX_PWM`
ships at 80 of 255 for the bench; raise it once direction and tick count are proven.
It stops the motors by itself if the bridge goes quiet for 0.5 s.

**The rover currently runs the team's ESP32 sketch, not this firmware.** It speaks
`HELLO,1` / `DRIVE,<seq>,<left pwm>,<right pwm>` / `STOP,<seq>` and reports
`RC,<ch5>,<left>,<right>` (CH5 > 1500 = the RC transmitter has taken over), open loop
with no encoders and a 300 ms host timeout. `rover_bridge.py` speaks it with
`protocol:=drive`, which is the launch default (`mcu_protocol:=drive`; `:=cac` for the
table below). m/s become pwm through `max_wheel_speed` (wheel m/s at pwm 255, default
0.419 from the 50 rpm motors and 0.160 m wheel: measure it) and are capped at
`pwm_limit` (default 80 of 255). Before trusting it on the ground, check: the sketch's
FR pins (array PWM 4 / DIR 16, header comment PWM 16 / DIR 4: one is wrong, and if the
wiring follows the comment FR runs at full speed whenever it goes forward); GPIO 12
(RL DIR) is a boot strapping pin, so the ESP32 may not boot if the driver pulls it
high; and set the receiver failsafe (CH5 low, throttle centred), since in manual mode
the sketch only stops when iBUS frames stop, and the FS-iA10B keeps sending them.

Most ESP32 boards show up as `/dev/ttyUSB*`, not `/dev/ttyACM0`, so pass `mcu_port`.
Use the `/dev/serial/by-id/` path: a board with a CP2102 has the same USB ID as the
RPLidar, and the `/dev/rplidar` udev rule matches it too.

Serial protocol, 115200 baud, ASCII lines:

| Direction | Line | Meaning |
|---|---|---|
| host to board | `V <left m/s> <right m/s>` | target wheel speeds, sent at 20 Hz |
| host to board | `S` | stop now |
| board to host | `E <left ticks> <right ticks>` | cumulative encoder counts, every 20 ms |
| board to host | `I <text>` | info message |

**2. Packages** (on the rover's computer):

On a Jetson, `scripts/jetson_setup.sh` installs all of this. Otherwise, with `jazzy` or `humble`:

```bash
sudo apt install ros-$ROS_DISTRO-rplidar-ros ros-$ROS_DISTRO-slam-toolbox ros-$ROS_DISTRO-teleop-twist-keyboard \
                 ros-$ROS_DISTRO-nav2-map-server ros-$ROS_DISTRO-realsense2-camera ros-$ROS_DISTRO-rtabmap-ros \
                 ros-$ROS_DISTRO-robot-localization python3-serial
sudo usermod -aG dialout $USER     # serial port access; log out and back in
```

**3. Mount the RPLidar** to match the mode. slam_toolbox is 2D, so its scan must be level
(`lidar_tilt_deg` defaults to 0). `mapping:=rtabmap` expects the sim's mount, on the mast top at
0.90 m pitched 17 deg down (default 17). Set `lidar_tilt_deg` to the real angle either way,
because the map is built through it.

**4. Run.** The ports default to the udev links `/dev/rplidar` and `/dev/rover_mcu`, which
`scripts/laptop_setup.sh` makes on a laptop (it also adds you to dialout, removes brltty,
and stops lid-close suspend). Without them pass `lidar_port:=` and `mcu_port:=` with the
`/dev/serial/by-id/` paths.

```bash
ros2 launch cac_sim rover_real.launch.py model:=cac_bot rviz:=true
#   mcu_protocol:=drive (default, team sketch) | cac (firmware/rover_base)
#   pwm_limit:=80  max_wheel_speed:=0.419      drive protocol only
#   lidar_baud:=256000 (default: A2M12, A3) | 115200 (A1, A2M8) | 1000000 (S2)
#   encoders:=false     no encoders: odometry is dead-reckoned from the commands
ros2 run teleop_twist_keyboard teleop_twist_keyboard     # second terminal: i forward, j/l turn, k stop
ros2 run nav2_map_server map_saver_cli -f ~/arena_map    # save the map
```

`rover_bridge.py` stops the rover if `/cmd_vel` goes quiet for 0.5 s, if the
serial link drops, or on `ros2 topic pub --once /estop std_msgs/msg/Bool "{data: true}"`.
Its link state is on `/rover/status`. Speed is capped at 0.30 m/s and
0.8 rad/s; change `max_linear` and `max_angular` to adjust.

**5. Calibrate**, with the wheels off the ground first, then on the floor:
- **Direction:** a forward command must move both sides forward. If not, flip `INVERT_L`/`INVERT_R` in the firmware.
- **Distance:** drive 2 m and compare `/odom` with a tape measure. Fix `ticks_per_rev` or `wheel_radius`.
- **Turning:** command a full turn. Skid steer slips sideways to turn, so wheel odometry over-reports the angle. Raise the bridge's `track_scale` parameter until `/odom` reads 360 deg. In the sim it needed about 3.6x.

Tested so far against a simulated board on a virtual serial port, not on
hardware. Commanded motion and published odometry agreed to the millimetre and
0.1 deg, and the rover stopped when commands ended.

**The wall rule still applies.** A level 2D scan in the arena sees mostly the
walls, and the rules forbid mapping or navigating on them in competition. Use
the slam_toolbox map for bring-up and testing. For competition use `mapping:=rtabmap`, and set
`lidar_range_max` once the value is agreed with the judges.

---

## Bench tests without the rover

Both of these run with no rover. Neither needs the URDF, Gazebo or a wheel odometry source.

### RPLidar + RealSense mapping

`launch/sensor_mapping.launch.py` runs the two sensors together into RTAB-Map on a hand-held or
cart rig. It uses its own settings, not the rover's in `rtabmap.launch.py`.

```bash
sudo apt install ros-$ROS_DISTRO-rplidar-ros ros-$ROS_DISTRO-realsense2-camera ros-$ROS_DISTRO-rtabmap-ros \
                 ros-$ROS_DISTRO-nav2-map-server
sudo usermod -aG dialout $USER     # serial port access; log out and back in

ros2 launch cac_sim sensor_mapping.launch.py mapping:=false rviz:=true   # look at the sensors first
ros2 launch cac_sim sensor_mapping.launch.py rviz:=true                  # hand-held: visual odometry
ros2 launch cac_sim sensor_mapping.launch.py odom_source:=icp rviz:=true # level lidar on a cart
ros2 launch cac_sim sensor_mapping.launch.py mapping:=slam_toolbox rviz:=true  # 2D slam_toolbox, level lidar
#   lidar_port:=/dev/ttyUSB0  lidar_baud:=256000 (default: A2M12, A3) | 115200 (A1, A2M8) | 1000000 (S2)
#   lidar_scan_mode:=Standard (default, 360 points) | Boost | Sensitivity (~1180, varying length)
#   lidar_tf:='0 0 0.10 0 0 0'   lidar relative to the camera: x y z yaw pitch roll, m and rad
ros2 run nav2_map_server map_saver_cli -f ~/test_map                     # save the map
```

Measure `lidar_tf` on your rig. Then put something in front of it: if it appears behind in RViz,
add 3.14159 to the yaw. The camera needs a USB 3 port. The map database, `~/.ros/sensor_mapping.db`,
is wiped at each start, so save anything you want to keep first.

The launch sets `FASTRTPS_DEFAULT_PROFILES_FILE` to `config/fastdds_large_images.xml` for its own
nodes, because camera frames this size mostly fail to arrive over default Fast DDS. A
`ros2 topic hz` on an image in another terminal needs the same variable, or it reads low.

### Motor bridge

`launch/bridge_test.launch.py` runs `rover_bridge.py` against `scripts/fake_rover_base.py`, a
simulated board that speaks the protocol of `firmware/rover_base/rover_base.ino` on a virtual
serial port, watchdog included. `fake_rover_base.py --protocol drive` plays the team's ESP32
sketch instead: HELLO / DRIVE / STOP, RC telemetry, and the 300 ms host timeout.

```bash
ros2 launch cac_sim bridge_test.launch.py
ros2 run teleop_twist_keyboard teleop_twist_keyboard     # second terminal
ros2 topic echo /rover/status                            # third terminal
ros2 launch cac_sim bridge_test.launch.py mcu_port:=/dev/rover_mcu   # the real board (team sketch); motors will turn
```

The simulated wheels never slip, so this tests the link and the arithmetic, not odometry on the
ground. Commands keep driving for up to `cmd_timeout` (0.5 s) after they stop, by design.

## Jetson Orin Nano

The rover computer. JetPack 6 is Ubuntu 22.04, so it runs **ROS 2 Humble**. Nothing on the
rover side needs Jazzy, and nothing needs Gazebo.

**Setup, once:**

```bash
git clone <this repo> ~/cac_sim
bash ~/cac_sim/scripts/jetson_setup.sh          # ROS packages, udev (/dev/rplidar), build, power mode
bash ~/cac_sim/scripts/jetson_setup.sh --yolo   # also the YOLO venv; then follow what it prints
```

The YOLO step ends with two things to do by hand, because the versions change with each
JetPack:
1. Install NVIDIA's CUDA PyTorch wheel; see the Ultralytics "NVIDIA Jetson" guide.
2. Build a **TensorRT engine on the Jetson itself**. An engine only runs on the GPU and TensorRT
   version it was built with, so never copy one over from a PC:
   `yolo export model=best.pt format=engine half=True imgsz=640 device=0`.

**Run** (leave RViz off on the Jetson; run it from a laptop on the same `ROS_DOMAIN_ID`):

```bash
ros2 launch cac_sim rover_real.launch.py mapping:=rtabmap lidar_port:=/dev/rplidar \
    yolo:=true yolo_weights:=~/cac_ws/yolo_models/best.engine
#   profile:=pc        full RTAB-Map settings instead of the Jetson ones
#   yolo_rate:=8       max YOLO frames/s (default 8)
#   lidar_range_max:=  the wall rule cap, m
```

**What `profile:=jetson` changes** (`JETSON_PARAMS` in `launch/rtabmap.launch.py`; it is the
default in `rover_real.launch.py`):
- map nodes at 1 Hz instead of 2 (`Mem/STMSize` 15 keeps the same 15 s window);
- 300 loop-closure features instead of 500, and 600 registration features instead of 1000.

The camera runs at 640x480 at 15 Hz, with aligned depth and its IMU. The driver's own point cloud
is off, and YOLO is capped at 8 frames/s.

Checked by rebuilding run 14's database at each setting (`rtabmap-reprocess`, with `-skip 1` for
1 Hz) and scoring against truth:

| run 14 | map nodes | position error, mean / max | boulders in grid | false cells | CPU time | peak RAM |
|---|---|---|---|---|---|---|
| PC settings | 142 | 0.25 / 0.40 m | 8/9 | 155 | 73 s | 0.84 GB |
| **Jetson settings** | **80** | **0.25 / 0.40 m** | **8/9** | **62** | **43 s** | **0.63 GB** |

The run lasted about 4.5 minutes, so the Jetson settings use about 0.16 of one core on this
PC's Ryzen 7 7840HS. The Orin Nano's cores are several times slower, but that still leaves
most of its six cores free. Most of the false cells, under either setting, are the edge of
the cube pile, which the scorer does not count as a real object.

**Tested on Humble, not on a Jetson yet.** In a `ros:humble` container, with a simulated motor
board on a virtual serial port and stand-in camera, IMU and lidar topics:
- the package builds and every script compiles under Python 3.10;
- all RTAB-Map parameters are known to Humble's RTAB-Map;
- the `mapping:=rtabmap` launch comes up with `/odom` at 20 Hz, the EKF at 50 Hz and map
  updates at 0.94 Hz, and publishes `map -> base_footprint`.

Without hardware, the lidar driver exits and the RealSense driver waits for a camera. Still to
check on the real board: frame rates with the real camera, the TensorRT engine, and
`tegrastats` under load.

### Real rover: the autonomy stack (`rover_autonomy.launch.py`)

The nodes the sim runs in `autonomy.launch.py` (marker localizer, crater detector, keep-out
band, Nav2, the sensor-only mission) on the real cac_bot, through `rover_bridge.py` and the
team's ESP32 sketch. **The ESP32 link carries the wheels only**, so the mission runs
`--drive-only`: every phase as in the sim, but arm moves return at once, a "scoop" stops at
the approach point without pushing into the pile, and the unload is a pause at the drop line.

```bash
# 0. measure the mounts first: sensor origin height above the ground (m), camera pitch (deg down)
# 1. bring-up only; drive with teleop, watch the anchor and the craters
ros2 launch cac_sim rover_autonomy.launch.py camera_height:=0.42 camera_pitch_deg:=0 lidar_height:=0.55
ros2 run teleop_twist_keyboard teleop_twist_keyboard
ros2 topic echo /localization/status       # "initialized": true once 5 tag fixes agree
ros2 topic echo /crater/status
# 2. the mission, wheels only (pile:=X,Y skips the pile search: face x, lane y, arena metres)
ros2 launch cac_sim rover_autonomy.launch.py camera_height:=... mission:=true
ros2 topic echo /mission/status
# stop the wheels at any time; the bridge holds them until false
ros2 topic pub --once /estop std_msgs/msg/Bool '{data: true}'
```

Defaults are from the 2026-11-29 bring-up: level lidar (`lidar_tilt_deg:=0`), ICP odometry
(the team sketch has no encoders), `swap_sides:=true` (the real wiring), `pwm_limit:=80`,
`profile:=jetson`, database `~/.ros/real_rover.db` (**RTAB-Map deletes it at every start**).

**On the day, the berm position.** CAC gives the berm zone centre relative to the starting
zone's top-left corner: X m right, Y m **down**, as on the rulebook diagram. Pass it as given:
`berm:=X,Y`, plus `arena:=L,W` if you measured the arena (default `1,4.25` and `9,5`). Both
launches take them (`autonomy.launch.py` too, for sim tests; the sim world itself stays 9 x 5).
The other zones follow from the printed sizes:
- start zone: 2 x 2 m, top-left;
- construction zone: 2 x 1.5 m, bottom-left, grown to cover the berm if needed;
- excavation zone: the last 1.5 m.

The pile look-outs and the berm approach move with them. Check the numbers first with
`CAC_BERM=X,Y CAC_ARENA=L,W python3 scripts/arena_layout.py`. It refuses a berm outside the
arena and warns if it is not in the bottom-left corner, which usually means X and Y are swapped.

Before the first run with the wheels on the ground:
- **Mounts.** `camera_height`, `camera_pitch_deg` and `lidar_height` go into the URDF. The localizer
  rejects every tag fix whose solved camera height is more than 0.12 m off the URDF's, and
  the sim default is 0.60 m (15 deg down; lidar 0.70 m, top of the rover 0.72 m, for the
  0.75 m rule).
- **Tags.** TWO start-zone tags, as at `gen_competition.MARKERS`: ID 0 on the west wall at
  (0.04, 4.00) facing east, and ID 1 on the zone's south edge at (1.00, 3.05) facing north. Both
  have their plate top 0.45 m up (`tag_top:=` if mounted otherwise; was 0.60 until the
  camera came down to 0.60 m), on a 0.25 m plate with a 0.184 m black square. ArUco DICT_4X4_50
  is the default; for AprilTag 36h11 pass `tag_family:=apriltag`, to the sim too. Print them
  with `scripts/gen_markers.py [--family apriltag] --ids 0 1`. A tag placed 0.2 m off moves
  the whole arena frame by about that much. Why these two: over 7 runs' ground-truth traces
  they were in view 261 s and 209 s, and together 146 s; the other two rulebook spots got 16 s and 99 s.
- **Wheels up.** Check that forward drives forward, that a left turn (`angular.z` > 0) turns
  left, and that `/estop` stops the wheels. Fix the direction with `swap_sides`, `invert_left`
  and `invert_right`.
- **Lidar direction.** If driving forward shows up as backward `/odom_icp`, set `lidar_yaw_deg:=180`.
  This was suspected on 2026-12-01 and has not been checked yet.
- **Speed.** `max_wheel_speed` is the wheel speed at pwm 255. It is computed (50 rpm x 0.160 m), not
  measured. Odometry here is ICP, so it only affects how fast the rover goes for a given
  `/cmd_vel`.

**Bench-tested on Humble** (2026-12-13, the `cac-humble-nav` container, no hardware), against
`fake_rover_base.py --protocol drive`. This fake board plays the team sketch: HELLO_ACK, DRIVE and
STOP with ACKs, RC telemetry, and the 300 ms host timeout.
- every node comes up: Nav2, RTAB-Map, ICP odometry, the localizer, the crater detector and the keep-out band;
- TF has the measured camera mount (z 0.420 m, pitch 5 deg, from the launch arguments);
- `/cmd_vel` turns into DRIVE pwm. `/estop` sends STOP and holds the wheels against commands. A left
  turn with `swap_sides` sends (+15, -15) on the MCU's channels;
- `/localization/status` is published. The mission starts its anchor search, turning in 30 deg
  steps, and stops cleanly on Ctrl-C.

Not tested: anything with a real sensor, and the mission past ANCHOR (no tags in view).

**With the 4-servo arm** (`arm:=servo`): `rover_real.launch.py` loads the servo URDF and
Nav2's `cac_bot_servo` footprint; `rover_autonomy.launch.py` also starts bot_arm's
`servo_driver.py` on the real servos (`arm_backend:=serial|pca9685|none`, `arm_port:=`,
`arm_start_pose:=`, `arm_gui:=`) with `rsp:=false`, and with `mission:=true` runs the digging
mission (`--real --arm servo`, `scoops:=`, `curls:=`) instead of the drive-only one.

```bash
ros2 launch cac_sim rover_autonomy.launch.py camera_height:=... arm:=servo arm_backend:=serial \
    arm_port:=/dev/ttyUSB1 mission:=true
```

Bench-checked on Jazzy without hardware (2026-12-21, `arm_backend:=none`): the driver comes
up, the arm joints are on `/joint_states`, Nav2 has the servo footprint. Not run on the robot.
The hopper **gate has no servo**, so gate commands reach nothing; the dig poses come from the
sim. The `cac_rover` repo (branch `autonomy-servo-arm`) carries this plus `bot_arm/`.

### Safety monitor (`safety_monitor.py`)

Both launches start it. It watches for what the pose estimate cannot show and publishes
`/safety/status` (JSON, 5 Hz). It never drives the rover: the mission reacts, and the hard
stops stay in `rover_bridge.py` (silent `/cmd_vel`, `/estop`, serial drop) and the ESP32 watchdog.

| it reports | how | the mission then |
|---|---|---|
| `stuck: slip` | the wheels (`/odom`) moved >= 0.2 m in 2 s, the lidar scans (matched by 2D ICP, ground and rover points dropped) agree on < 35 % of it, twice in a row | Nav2 leg: cancel, back out 0.3 m (reverse stays guarded), plan again. Push into the pile: counts as a stall. Dig approach: stop digging this lane. Berm run-in: back out, try once more |
| `stuck: stall` | forward/back speed commanded for 3 s, wheels moved < 3 cm | as above |
| `tilt: warn / stop` | base_link roll/pitch from the IMU orientation (accelerometer only if there is none), 10 Hz: >= 12 / >= 20 deg, held 0.3 s (> 35 deg at once). The raw accelerometer swung 2 <-> 24 deg in 0.1 s on a normal run | `stop`: same as stuck, on forward moves |
| `map_jumps` | map -> odom moved >= 0.3 m or 10 deg at once (RTAB-Map loop closure) | logged |
| `anchor_jumps` | arena -> map moved as much (the tags re-anchored) | a Nav2 goal already sent is sent again |

A trip only counts if it started after the move did, and reverse moves ignore trips (they
are the recovery). With no monitor running, nothing trips and the mission behaves as before.
On the rover, `/odom` is the bridge's dead reckoning of the commanded speeds (no encoders), so
"the wheels say" means "we commanded"; that is still the right test for spinning in place.

```bash
ros2 topic echo --field data /safety/status
python3 -m pytest -q tests       # the detection logic on synthetic scans, no ROS
```

### Field tools: preflight, calibration, run log and report

A test day on the real rover, in order:

```bash
# 1. stack up, mission off
ros2 launch cac_sim rover_autonomy.launch.py camera_height:=... camera_pitch_deg:=... lidar_height:=...
# 2. is everything alive? PASS / WARN / FAIL, exit 1 on any FAIL
python3 scripts/preflight.py
# 3. calibrate, in this order; each prints the launch argument to change
python3 scripts/calibrate.py mounts               # parked facing the tags: camera height / pitch
python3 scripts/calibrate.py direction --yes      # 0.3 m and back: wheel direction, lidar mount, turn sign
python3 scripts/calibrate.py drive --dist 3 --yes # max_wheel_speed  (--tape: type in a taped distance)
python3 scripts/calibrate.py spin --yes           # track_scale (skid steer skates on sand over a hard floor)
# 4. restart with the new arguments, run the mission; every run is logged
ros2 launch cac_sim rover_autonomy.launch.py ... max_wheel_speed:=... track_scale:=... mission:=true
# 5. afterwards
python3 scripts/run_report.py ~/cac_runs/real/<date_time>
```

- **`preflight.py`** checks:
  - topic rates;
  - lidar returns and a clear lens;
  - camera exposure and valid depth;
  - IMU gravity and that the rover is parked level;
  - the bridge (serial, HELLO_ACK, not on RC, not e-stopped);
  - the TF chain, the tag fix and `/safety/status`;
  - on a Jetson: power mode, temperature and free disk.

  `--sim` runs the same checks against `autonomy.launch.py`.
- **`calibrate.py direction`** settles "lidar mounted backwards, or motors reversed?" from
  data. The camera is the referee: it faces forward, so on a forward command the depth straight
  ahead must shrink. Face something 1-3 m away. It then compares `/odom_icp` and checks
  that a left command turns left (gyro).
- **Every run is logged** (`record:=true` is the default). `~/cac_runs/real/<date_time>/` gets:
  - `log.jsonl`: the mission, safety, localisation and bridge status, the estimated path, and each tag fix against the fused pose;
  - a camera frame every second in `frames/` (YOLO data);
  - `power.csv`, the energy log.

  `run_report.py` turns it into `report.md`: outcome, time per phase, recoveries, safety events,
  localisation (tag vs fused pose, the error proxy without ground truth) and distance. In the
  sim, `autonomy.launch.py record:=true` does the same into the run directory.

---

## Repository layout

```
urdf/rover.urdf.xacro        the rover: frame, hopper + gate, loader arm, RealSense, tilted RPLidar, IMU
worlds/competition.sdf       rulebook arena replica (generated by scripts/gen_competition.py)
worlds/cac_arena.sdf         earlier general arena with the ArUco marker route
launch/sim.launch.py         Gazebo, robot spawn, ROS <-> Gazebo bridges
launch/rtabmap.launch.py     EKF + RTAB-Map (+ rtabmap_viz)
launch/marker_nav.launch.py  ArUco marker detection and route following (cac_arena world)
launch/rover_real.launch.py  REAL rover: RPLidar + rover_bridge + slam_toolbox, or RealSense +
                             RTAB-Map (+ YOLO, RViz); Jetson settings by default; arm:=servo
launch/autonomy.launch.py    full autonomy in Gazebo (variant:= seed:= arm:=servo evaluate:=)
launch/rover_autonomy.launch.py  the same stack on the REAL rover (arm:=servo: bot_arm + digging)
launch/nav.launch.py         Nav2 (Smac Hybrid-A*, RPP, STVL); model:= cac_bot | cac_bot_servo
launch/servo_arm_sim.launch.py   the servo arm alone in the competition world
meshes/cac_bot/servo_arm/    the BOT_URDF base and arm meshes
config/slam_toolbox_rover.yaml, config/rover_real.rviz   for rover_real.launch.py
firmware/rover_base/         ESP32 + two MDD10A motor and encoder firmware for rover_bridge.py
config/mapping.rviz          RViz view: map, lidar, robot, YOLO
config/route.yaml            marker route for cac_arena
models/                      terrain heightmaps, ArUco markers, sand pile

scripts/
  arena_layout.py            the rulebook arena in code: zones, berm target, obstacles
  gen_competition.py         builds worlds/competition.sdf + heightmap from arena_layout.py
  gen_terrain.py             heightmap generator
  competition_mission.py     the 2-cycle dig / carry / unload mission
  loader_mission.py          loader primitives (lane holding, pivot-point steering, arm moves)
  spawn_cubes.py             spawns the cube pile to dig
  autonomous_mission.py      the sensor-only mission (Nav2 legs, pile finder, dig, carry, unload);
                             --arm servo, --drive-only, --real
  arena_variants.py          random arena layouts + the passability checks (disc and drivable box)
  run_autonomy_suite.py, evaluate_run.py   batch runs and the referee (result.json, rule events)
  crater_detector.py         craters from the depth cloud (/crater/points; /crater/pause)
  boulder_fill.py            discs behind half-seen boulders (off by default)
  servo_dig_demo.py          the servo arm's dig cycle on its own
  rover_bridge.py            REAL rover: /cmd_vel <-> motor controller over serial, /odom
  safety_monitor.py          stuck (wheels vs lidar) / tilt / localisation jumps -> /safety/status
  preflight.py, calibrate.py  REAL rover field day: health check; direction / speed / turn / mount calibration
  run_logger.py, run_report.py  per-run log (status, path, tag-vs-estimate, frames, energy) -> report.md
  jetson_setup.sh            REAL rover: one-time Jetson Orin Nano setup (ROS Humble packages, udev, YOLO venv)
  yolo_obstacles.py          YOLO on the RealSense, detections into the map
  yolo_dataset.py            auto-labelled YOLO training images from the simulator
  aruco_detector.py, marker_mission.py, gen_markers.py, gen_route_markers.py
                             ArUco marker route on the cac_arena world
  mapping_tour.py, map_snapshot.py, pose_sample.py, run_tour.sh
                             mapping evaluation tools (coverage tour, map and pose scoring)
  arm_control.py, arm_kinematics.py, sand_gripper.py, sand_score.py,
  park_for_dig.py, spawn_sand.py, gen_sand.py
                             LEGACY: the earlier 4-DOF backhoe arm and sphere sand. The current
                             rover uses the 1-DOF loader, so these do not match the URDF
```

---

## Known limitations

- **The mission uses simulator ground truth** for its own position and for the cube positions.
  Replacing those with RTAB-Map's position and the map is the next step towards real autonomy.
- **The position estimate is about 0.25 m off on average** (worst about 0.45 m), no better
  than odometry alone. Everything in the map is shifted by that much. The heading is good (about
  1 deg).
- **Craters are not mapped** by either sensor yet.
- **The hopper does not always empty fully.** The floor's low end is 0.10 m off the ground,
  exactly one cube high, so cubes back up once the ground behind the gate is covered. The
  stepped unload helps, but 0-8 cubes can stay aboard. Real sand will behave differently: it
  will not slide down a bare 24 deg floor at all, so it needs a slick liner or vibration.
- **Cubes are not sand.** Gazebo has no granular material, and 0.10 m cubes at 0.3 kg each stand
  in for it. The volume score counts cubes, not sand density.
- **The rover is 0.86 m wide across the wheels**, over the rulebook's 0.75 m limit. The sim
  keeps that track because the traction tuning was done at it.
- **YOLO in sim needs fine-tuned weights**, which this repo does not ship. See section 4.
- **Servo robot, sim (2026-12-21):** runs still go past 600 s (the first cycle's carry estimate
  is the old robot's, so it starts a second scoop it has no time for), and on the way back it
  scrapes boulders when its position estimate drifts 0.13-0.19 m. The hopper gate has no
  servo on the real robot, and the dig poses are untested on the real arm.
- **Nothing has run on a real Jetson or real sensors yet.** The real-rover launch is tested on
  Humble with simulated hardware only. See [Jetson Orin Nano](#jetson-orin-nano).

## License

MIT
