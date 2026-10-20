# cac_sim

Gazebo Harmonic simulation of the Caterpillar Autonomy Challenge 2026 arena, with an RTAB-Map
SLAM stack for a single-camera rover. Targets **ROS 2 Jazzy on Ubuntu 24.04**.

This is no longer a skeleton. The rover drives, the camera intrinsics are verified against
renderer geometry, an ArUco A → B → C route completes end-to-end, and RTAB-Map maps a full
18-waypoint coverage tour without dropping a frame. What is *not* solved is metric accuracy:
loop closure fails on sand-on-sand imagery, so the map is still metres wrong in places. See
**Where this actually stands** below.

> **Repo lineage.** This repo is the Jazzy + Harmonic line. The Humble + Fortress line is frozen
> at `~/cac_ws/src/cac_sim` and carries a `COLCON_IGNORE` so it does not build. Both declare the
> ROS package name `cac_sim`, which is deliberate — every `ros2 launch cac_sim ...` command and
> every `GZ_SIM_RESOURCE_PATH` entry stays valid — but it also means **only one of them may be
> visible to colcon at a time.**

---

## Three rules that shaped every design decision here

Read these before you change anything, because each one closes off an approach that would
otherwise be obvious.

**1. Cameras are scored against you.** Zero cameras scores 120 points, one camera 60, two
cameras 0, and every camera beyond two costs another 30. So the rover carries exactly one camera
and the whole stack is built around that. A second camera is not a free upgrade, it costs 60
points, which is more than half the lowest autonomy tier.

This is worth a serious team conversation before you commit. A lidar plus beacon solution with
no cameras is worth 120 points, but beacons cannot be decoded the way markers can, so you lose
the absolute pose fixes that markers give you. One camera plus markers is the middle path this
package assumes.

**2. You cannot use the walls.** The rules forbid using arena walls for mapping, navigation or
collision avoidance, and require you to prove it to the inspection judges. In a 9 x 5 m box the
walls are the strongest geometry in the scene, so any SLAM front end will lock onto them if they
exist.

This is why `cac_arena.sdf` has no walls at all. Building them out makes the rule structural
rather than something you have to keep remembering. Everything the robot may legally localise
against is present: terrain relief, boulders, the central column, and the four starting-zone
markers. If your stack works here it works at inspection.

**3. No compass, no GPS.** The IMU in `rover.urdf.xacro` has no magnetometer element, so there
is no compass contribution to explain away. The EKF config takes yaw *rate* and linear
acceleration from the IMU but never absolute orientation. Keep it that way.

A fourth rule shapes the route markers specifically: CAC bars marker placement on the arena
floor, caps you at four markers placed during setup and removed afterwards, and penalises the
"breadcrumbs" approach by 50 points. So `cac_arena.sdf` contains only the four rule-legal
starting-zone markers. The A/B/C route stands are spawned **at runtime** by
`gen_route_markers.py` and are an evaluation aid, not a competition subsystem —
`route_markers:=false` leaves them out entirely.

---

## Setup

```bash
# ROS 2 Jazzy + Gazebo Harmonic on Ubuntu 24.04.
sudo apt install ros-jazzy-rtabmap-ros ros-jazzy-robot-localization \
                 ros-jazzy-ros-gz ros-jazzy-aruco-ros

mkdir -p ~/cac_ws/src && cd ~/cac_ws/src
cp -r /path/to/cac_sim_jazzy .
cd ~/cac_ws && colcon build --symlink-install
source install/setup.bash
```

Run it:

```bash
# terminal 1 — sim. gui:=false runs a true headless `gz sim -s` (~1.0 RTF, worth it for physics work)
ros2 launch cac_sim sim.launch.py

# terminal 2 — SLAM
ros2 launch cac_sim rtabmap.launch.py

# terminal 3 — drive it
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Or run the autonomous ArUco route instead of teleop:

```bash
ros2 launch cac_sim marker_nav.launch.py
```

Regenerate the terrain with a new obstacle layout before each test:

```bash
python3 scripts/gen_terrain.py --seed 42
```

**Re-paste the `<size>` line it prints into both heightmap blocks in `worlds/cac_arena.sdf`
every time you change the seed.** Gazebo normalises heightmap greyscale by the image's
brightest pixel rather than by 255, so the correct Z depends on the terrain's own peak, and the
peak changes with the seed. Getting this wrong buries the rover below grade at spawn — it cost
weeks once already.

### Gazebo CLI, post-port

The CLI is `gz`, not `ign`. If you are reading an older note or a StackOverflow answer:

| Fortress | Harmonic |
|---|---|
| `ign gazebo` | `gz sim` |
| `ign topic` / `ign service` / `ign sdf` | `gz topic` / `gz service` / `gz sdf` |
| `IGN_GAZEBO_RESOURCE_PATH` | `GZ_SIM_RESOURCE_PATH` |
| `IGN_PARTITION` | `GZ_PARTITION` |
| `ignition-gazebo-*-system` | `gz-sim-*-system` |
| `ignition::gazebo::systems::*` | `gz::sim::systems::*` |
| `ignition.msgs.*` (bridge) | `gz.msgs.*` |

---

## What sim will and will not tell you

Sim validates **logic**, not **thresholds**.

Gazebo renders clean, noise-free, perfectly lit images. Feature counts here will be far more
optimistic than anything the D455 gives you on real dry tilled sand, and the wheel odometry is
far better than sand slip will allow. Every numeric threshold in `rtabmap.launch.py` is a
placeholder to be re-tuned on hardware.

What sim genuinely buys you is the state machine: localise from the starting zone, cross the
obstacle field, detect and avoid boulders and craters, reach the excavation zone, return.
Getting that sequencing correct without a physical rover is worth several weeks.

**Two measurement rules, learned expensively.** Both are non-negotiable when you evaluate
anything here.

1. **Never trust `/odom` to tell you whether the rover moved.** It integrates commanded wheel
   rotation, so a stuck rover with freely spinning wheels reports metres of phantom travel.
   Use `/ground_truth/pose` (50 Hz, published by the `PosePublisher` in `rover.urdf.xacro`).
   Never let the autonomy stack subscribe to it — it does not exist at competition.
2. **Probe spheres are the fastest way to map collision geometry.** Spawn small spheres at known
   (x, y) via `/world/cac_arena/create` and read where they rest: falling forever means no
   collision there, and rest height minus the radius is the collision surface. Size the probe
   *well under* the relief you are measuring — a 0.1 m sphere bridges the mouth of these craters
   and reads back flat grade, which once produced a completely spurious result. Use 2 cm probes
   for crater-scale features.

---

## Where this actually stands

Measured on Jazzy + Harmonic after the traction fix.

| Capability | Status |
|---|---|
| Rover spawns level and drives | ✅ 96-98% of commanded straight-line speed |
| Turn in place | ✅ 95-99% of commanded yaw rate (was 20% pre-fix) |
| Camera intrinsics | ✅ `fx=fy=446.998, cx=424, cy=240`, fit over 145k cloud pixels to 0.000% error |
| Ground truth | ✅ `/ground_truth/pose` at 50 Hz |
| ArUco detection + A → B → C route | ✅ completes end-to-end; errors 0.19 / 0.25 / 0.03 m |
| RTAB-Map full coverage tour | ✅ 18/18 waypoints, 122 s sim time, no freezes, 322-node graph |
| Map metric accuracy | ❌ ~47-53% of mapped area inside the arena; boulders offset 0.5-1 m |
| Loop closure | ❌ 0 accepted during a tour |
| Crater detection / avoidance | ❌ not built — and not currently testable, see below |
| Excavation, transport, berm building | ❌ entirely absent |

---

## Known gaps, roughly in priority order

**Craters are the hard problem and this package does not solve them — and right now it cannot
even pose the question.** Two separate things are wrong, and they must be fixed in this order.

*First, the craters are not solid.* Flat grade is correct to 2 mm, but the crater bowls are
missing from the collision heightfield: a 2 cm probe dropped at the centre of the crater at
(3.54, 4.16) rests at 0.355 where the heightmap image says 0.106, and probes dropped into the
other two roll straight out. Suspected cause is that the collision heightfield is built at a
much coarser vertex spacing than the 513x513 image (57 px/m), so a 0.41-0.45 m crater falls
between collision samples while grade is preserved. Unconfirmed. Until this is fixed, the rover
physically cannot fall into a crater, so no avoidance logic can be validated here.

*Second, even with solid craters, a crater is a negative obstacle.* RTAB-Map's occupancy grid
marks cells free, occupied or unknown based on where surfaces are, and a hole produces *no
return* rather than an obstacle. Nav2 will happily plan straight through one, and each crater
contact costs 20 points. You need a custom costmap layer that projects the depth cloud, fits a
local ground plane, and marks cells where the measured surface sits more than some threshold
*below* the expected plane. `Grid/MinGroundHeight` in the launch file is a blunt first
approximation, not a solution. This is the single highest-value thing to build next, and it is
the piece a downward-tilted camera exists to serve, which is why `cam_pitch` is a parameter you
should sweep.

**Loop closure fails on sand, and this is the reason the map is wrong.** RTAB-Map's place
recognition works — it proposes closures on deliberately retraced legs. Visual verification then
rejects them: thirty descriptor matches yielding *zero* geometric inliers against
`Vis/MinInliers: 12` is the sand-on-sand signature. A second rejection mode also appeared: three
candidates passed visual verification and were killed by the graph consistency check
(`RGBD/OptimizeMaxError: 3.0`, error ratios 3.5-4.9), because RTAB-Map reads odometry from TF —
which carries no covariance — and so stamps every neighbour link with a fixed
`odom_tf_linear_variance` of 0.001, i.e. a claimed 3.16 cm certainty on links that are really
11-16 cm off. **Nothing in the SLAM pipeline needs changing**; this is an input-quality problem.
`rtabmap.launch.py` now exposes an `odom_linear_variance` launch argument (default unchanged at
0.001) to A/B that gate. That A/B has **no valid run yet** — it is the top open task.

**Sand-slip odometry is not modelled, and the error is not where you would guess.** Gazebo's
contact model does not reproduce wheel sinkage on loose granular material, so real slip will be
much worse. Do not tune your EKF covariances on sim numbers. That said, the sim's error
structure is itself informative: measured per-0.5 s step against ground truth over 238 windows,
the EKF is *not* over-confident on average (1.7 cm linear, 0.96° yaw), but it is heavy-tailed and
the tail lives almost entirely in **arcs** — driving while turning — at 4.9 cm rms and 14.7 cm
max, against 0.9 cm for straight and 2.1 cm for turn-in-place. Skid-steer slips sideways in arcs
and wheel odometry cannot see it. That tail is exactly what killed the one real loop closure.

**Wheel friction is anisotropic on purpose, and one setting is a trap.** The wheels use
`fdir1` with `wheel_mu_long 0.9` rolling and `wheel_mu_lat 0.15` sideways. Isotropic 0.9 locks
turn-in-place *completely* — wheelbase 0.72 m against track 0.74 m maximises the scrub a
skid-steer turn depends on. A headless ground-truth-scored sweep found that **mu_lat 0.3 is not
between 0.5 and 0.15**: it reproducibly stalls the creep test at ~46% and locked a turn outright.
The sim is deterministic run to run, so this is a real non-monotonic failure mode, not noise.
**Re-sweep if you change wheel mass, radius or mu.** Do not assume low friction is uniformly
safe.

Related and still open: total lockup has recurred once in four tours even at mu_lat 0.15, at
(3.40, 1.78). Old and new freeze sites cluster near x ≈ 3.4 — (3.391, 2.306) and (3.40, 1.78) —
so a terrain feature there is plausible. Not yet probed.

**Marker detection is wired up, but not as SLAM landmarks.** `aruco_detector.py` publishes
detections and TF, and `marker_mission.py` runs a SEARCH / APPROACH / ARRIVED state machine that
servos on **tag bearing** rather than integrating `/odom` heading — deliberately, because wheel
odometry over-reports yaw. What is *not* done is feeding those detections to RTAB-Map as
landmark constraints. Given how feature-poor sand is and that loop closure is currently failing
outright, this is the most promising route to absolute pose fixes and is close behind crater
detection in priority.

Known smaller bugs in that path: waypoint B lands 0.25-0.38 m off
(likely off-axis approach, not investigated), numpy deprecation warnings at
`aruco_detector.py:161-163`, one `TF_NAN_INPUT` for `aruco_4` at acquisition, and
`marker_mission.py` raising `RCLError` on Ctrl-C because `stop()` publishes after context
shutdown.

There is also **no obstacle avoidance in the marker mission.** The straight-line clearance check
in `gen_route_markers.py` is the only protection — re-run it after any layout change. It also
checks route plates against the competition markers, because a route plate planted right behind
a competition marker gets its border covered and is never detected. That bug cost a 45 s search
timeout and an aborted run before the check existed.

**Ground clearance is 5 cm against 36 cm obstacles.** `base_link` sits at `wheel_r` = 0.16 m with
a 0.22 m thick body, so the chassis underside is 0.05 m off the ground, while boulders are
0.18 m radius spheres, i.e. 0.36 m tall. The rover cannot climb them and will high-centre; it
must route around, which needs steering logic it does not currently have. Worth revisiting body
height or wheel radius before tuning any planner.

**Wheel inertia is on the wrong axis (minor).** The wheel `<inertial>` blocks lack the
`rpy="1.5708 0 0"` their `<collision>` and `<visual>` carry, so `izz` — the spin-axis value — is
assigned to z while the wheels actually spin about y. About a 1.7x error on the spin axis. Not
load-bearing today, but correct it before tuning the controller.

**Excavation and berm building are entirely absent.** This package covers navigation only.
Excavation, transport and deposition are separate subsystems.

---

## One note connecting this to the machine vision course project

The RTAB-Map base is genuinely shared between the two projects, which is why building it once is
the right call.

The breadcrumb dispenser is not shared, and cannot be. CAC rules bar marker placement on the
arena floor, cap you at four markers placed during setup and removed afterwards, and
specifically penalise the "breadcrumbs" approach with 50 points. So the dispenser stays in the
course project and the sim, and comes off the rover before the competition.

The direction that transfers cleanly is the opposite one: whatever you learn here about how
visual SLAM degrades on feature-poor ground is exactly the evidence your patent application
needs for why a drop-trigger is necessary in the first place. That evidence now exists and is
quantified — see the loop-closure and arc-error numbers above.
