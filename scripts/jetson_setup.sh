#!/bin/bash
# One-time setup of a Jetson Orin Nano for the real rover (README, "Jetson Orin Nano").
#
#   JetPack 7.2+ (Ubuntu 24.04)  ->  ROS 2 Jazzy  (the target)
#   JetPack 6.x  (Ubuntu 22.04)  ->  ROS 2 Humble (still works)
#   The ROS distro follows the Ubuntu release. If /opt/ros/<distro> is missing (fresh flash)
#   this script adds the ROS apt source and installs ros-<distro>-ros-base first.
#   ~/cac_ws/src/cac_sim_main   ->  this repo (clone or symlink)
#
#   bash scripts/jetson_setup.sh            # packages, udev, build, power mode
#   bash scripts/jetson_setup.sh --yolo     # ...and the YOLO venv (needs the NVIDIA torch wheel, below)
#   POWER_MODE=MAXN_SUPER bash scripts/jetson_setup.sh   # another nvpmodel mode, by NAME (default 15W)
#   bash scripts/jetson_setup.sh --max-perf # also jetson_clocks (clocks pinned at max: benchmarking only)
#
# Safe to re-run. Every step prints what it does; nothing here touches the
# motor controller.
set -euo pipefail

# shellcheck disable=SC1091
. /etc/os-release
case "${UBUNTU_CODENAME:-$VERSION_CODENAME}" in
  noble) DEFAULT_DISTRO=jazzy;;     # JetPack 7.2+
  jammy) DEFAULT_DISTRO=humble;;    # JetPack 6.x
  *) echo "Ubuntu ${VERSION_ID:-?} is not 24.04 or 22.04: set ROS_DISTRO=... yourself" >&2; DEFAULT_DISTRO=;;
esac
DISTRO=${ROS_DISTRO:-$DEFAULT_DISTRO}
[ -n "$DISTRO" ] || exit 1
POWER_MODE=${POWER_MODE:-15W}     # POWER_MODE=MAXN_SUPER bash jetson_setup.sh for full speed
MAX_PERF=0; YOLO=0
for a in "$@"; do case $a in --max-perf) MAX_PERF=1;; --yolo) YOLO=1;; esac; done
WS=${WS:-$HOME/cac_ws}
REPO=$(cd "$(dirname "$0")/.." && pwd)

if [ -r /etc/nv_tegra_release ]; then echo "== $(head -1 /etc/nv_tegra_release)  (R39+ = JetPack 7, R36 = JetPack 6)"; fi

if [ ! -f /opt/ros/$DISTRO/setup.bash ]; then
  echo "== ROS 2 $DISTRO not installed: adding the ROS apt source (docs.ros.org, Ubuntu deb packages)"
  sudo apt-get update
  sudo apt-get install -y curl software-properties-common locales
  sudo add-apt-repository -y universe
  sudo locale-gen en_US en_US.UTF-8
  ver=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
        | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')
  curl -fL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.$(. /etc/os-release && echo "$UBUNTU_CODENAME")_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
  sudo apt-get update
  sudo apt-get install -y ros-$DISTRO-ros-base ros-dev-tools
fi

echo "== ROS packages for $DISTRO"
sudo apt-get update
sudo apt-get install -y \
  ros-$DISTRO-rtabmap-ros ros-$DISTRO-slam-toolbox ros-$DISTRO-robot-localization ros-$DISTRO-imu-filter-madgwick \
  ros-$DISTRO-rplidar-ros ros-$DISTRO-realsense2-camera ros-$DISTRO-xacro \
  ros-$DISTRO-robot-state-publisher ros-$DISTRO-teleop-twist-keyboard \
  ros-$DISTRO-nav2-map-server ros-$DISTRO-cv-bridge python3-serial python3-colcon-common-extensions \
  ros-$DISTRO-navigation2 ros-$DISTRO-spatio-temporal-voxel-layer python3-numpy python3-pil python3-yaml \
  ros-$DISTRO-v4l2-camera ros-$DISTRO-camera-calibration
# OpenCV: keep JetPack's own if it has cv2.aruco (JetPack 6 ships 4.8; marker_localizer.py
# handles the old and new aruco API). Otherwise Ubuntu's python3-opencv (24.04: 4.6, has aruco).
if python3 -c "import cv2, sys; sys.exit(0 if hasattr(cv2, 'aruco') else 1)" 2>/dev/null; then
  echo "   OpenCV $(python3 -c 'import cv2; print(cv2.__version__)') with aruco: kept"
else
  echo "   no OpenCV with aruco: installing python3-opencv"; sudo apt-get install -y python3-opencv
fi

echo "== udev: fixed names /dev/rplidar (CP210x), /dev/rover_mcu (CH340/CH9102) and serial access for $USER"
# The RPLidar's USB adapter is a Silicon Labs CP2102 (10c4:ea60).
echo 'KERNEL=="ttyUSB*", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE:="0666", SYMLINK+="rplidar"' \
  | sudo tee /etc/udev/rules.d/99-rplidar.rules >/dev/null
# /dev/rover_mcu: the ESP32 if its USB chip is a CH340 or CH9102 (rover_real.launch.py's default
# mcu_port). A CP2102 ESP32 collides with the lidar rule: use /dev/serial/by-id/ then.
printf '%s\n' \
  'KERNEL=="ttyUSB*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE:="0666", SYMLINK+="rover_mcu"' \
  'KERNEL=="tty[AU][CS][MB]*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d4", MODE:="0666", SYMLINK+="rover_mcu"' \
  | sudo tee /etc/udev/rules.d/99-rover-mcu.rules >/dev/null
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG dialout "$USER"     # takes effect at next login

echo "== build cac_sim (the Gazebo exec_depends are not needed on the rover; colcon does not ask for them)"
mkdir -p "$WS/src"
[ -e "$WS/src/cac_sim_main" ] || ln -s "$REPO" "$WS/src/cac_sim_main"
# shellcheck disable=SC1090
set +u; source /opt/ros/$DISTRO/setup.bash; set -u   # ROS setup scripts read unset variables
# The arm package, bot_arm: in the cac_rover repo it is the folder bot_arm/. colcon does not
# look for packages inside a package, so it gets its own link in src.
PKGS=cac_sim
if [ -d "$REPO/bot_arm" ] && [ ! -e "$WS/src/bot_arm" ]; then ln -s "$REPO/bot_arm" "$WS/src/bot_arm"; fi
if [ -e "$WS/src/bot_arm" ]; then PKGS="$PKGS bot_arm"; fi
cd "$WS" && colcon build --symlink-install --packages-select $PKGS

echo "== power mode: $POWER_MODE (by name; numbers differ between JetPack releases)"
# The clocks are left to DVFS: jetson_clocks pins every clock at its maximum for good, which
# costs watts with nothing running and is only worth it for benchmarking (--max-perf).
# List the modes with:  grep POWER_MODEL /etc/nvpmodel.conf
if [ -f /etc/nvpmodel.conf ]; then
  id=$(sed -n "s/.*POWER_MODEL ID=\([0-9]*\) NAME=$POWER_MODE[ >].*/\1/p" /etc/nvpmodel.conf | head -1)
  if [ -n "$id" ]; then sudo nvpmodel -m "$id"; else
    echo "   no mode named $POWER_MODE in /etc/nvpmodel.conf:"; grep POWER_MODEL /etc/nvpmodel.conf || true; fi
else
  echo "   /etc/nvpmodel.conf missing: not a Jetson? skipped"
fi
if [ "$MAX_PERF" = 1 ]; then sudo jetson_clocks || true; fi

if [ "$YOLO" = 1 ]; then
  echo "== YOLO venv at $WS/yolo_venv"
  # --system-site-packages: ROS (rclpy, cv_bridge) and JetPack's TensorRT come from
  # the system. numpy < 2: cv_bridge is built against numpy 1.x (24.04 and 22.04 both).
  sudo apt-get install -y python3-venv python3-pip
  python3 -m venv --system-site-packages "$WS/yolo_venv"
  "$WS/yolo_venv/bin/pip" install -U pip
  "$WS/yolo_venv/bin/pip" install 'numpy<2' ultralytics
  # FP16 export flag: quantize=16 in newer ultralytics, half=True in older ones
  FP16=$("$WS/yolo_venv/bin/python" -c "from ultralytics.cfg import DEFAULT_CFG_DICT as d; print('quantize=16' if 'quantize' in d else 'half=True')")
  cat <<EOF

  NEXT, by hand (versions move; follow the Ultralytics "NVIDIA Jetson" guide for
  your JetPack): replace the CPU torch/torchvision that pip just pulled with
  NVIDIA's CUDA wheels for YOUR JetPack (7.2 = CUDA 13 + Python 3.12;
  6.x = CUDA 12 + Python 3.10; a wheel for the other one will not load), then check
      ~/cac_ws/yolo_venv/bin/python -c "import torch; print(torch.cuda.is_available())"
  Then build the TensorRT engine ON THIS BOARD (an engine only runs on the GPU
  and TensorRT version it was built with):
      cd ~/cac_ws/yolo_models
      ~/cac_ws/yolo_venv/bin/yolo export model=best.pt format=engine $FP16 imgsz=640 device=0
EOF
fi
echo "== done. Log out and back in for the dialout group."
