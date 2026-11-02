cmake_minimum_required(VERSION 3.8)
project(cac_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  worlds
  urdf
  meshes
  models
  scripts
  config
  DESTINATION share/${PROJECT_NAME}
)

# Node entry points. These stay executable in scripts/ so they can also be run
# directly with python3 during debugging, without a rebuild.
install(PROGRAMS
  scripts/aruco_detector.py
  scripts/marker_mission.py
  # Real-rover bridge: /cmd_vel <-> motor controller (firmware/rover_base).
  scripts/rover_bridge.py
  # The arm stack. arm_control.py imports arm_kinematics.py as a sibling, so both
  # have to land in the same directory or the import fails only when run through
  # `ros2 run` and not when run directly out of scripts/ during debugging.
  scripts/arm_kinematics.py
  scripts/arm_control.py
  # Evaluation and bench tools, never the control path.
  scripts/sand_score.py
  scripts/park_for_dig.py
  scripts/spawn_sand.py
  scripts/sand_gripper.py
  scripts/spawn_cubes.py
  scripts/loader_mission.py
  # Competition replica; competition_mission.py imports arena_layout.py and
  # loader_mission.py as siblings.
  scripts/arena_layout.py
  scripts/competition_mission.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
