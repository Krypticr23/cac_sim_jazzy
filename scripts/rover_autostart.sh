#!/bin/bash
# Start the rover stack when the Jetson boots (systemd service "cac_rover").
#
#   bash scripts/rover_autostart.sh --install     # once: writes the service + settings file, enables it
#   bash scripts/rover_autostart.sh --uninstall   # stop it and remove the service
#   bash scripts/rover_autostart.sh               # what the service runs (also fine by hand)
#
# Settings (launch file, arguments, ROS_DOMAIN_ID) live in ~/.config/cac_rover/autostart.env,
# so changing them needs no reinstall: edit, then `sudo systemctl restart cac_rover`.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
SELF="$REPO/scripts/rover_autostart.sh"
CONF_DIR=$HOME/.config/cac_rover
CONF=$CONF_DIR/autostart.env
UNIT=/etc/systemd/system/cac_rover.service

case "${1:-}" in
--install)
  mkdir -p "$CONF_DIR"
  if [ ! -f "$CONF" ]; then
    cat > "$CONF" <<'EOF'
# Read by scripts/rover_autostart.sh at every start (sudo systemctl restart cac_rover).
ROS_DOMAIN_ID=0
WS=$HOME/cac_ws
LAUNCH_FILE=rover_autonomy.launch.py
# MEASURE these on the rover. Add mission:=true only if the wheels should move on their own
# (about 30 s after boot, mission_delay) with nobody at the keyboard.
LAUNCH_ARGS="camera_height:=0.60 camera_pitch_deg:=15 lidar_height:=0.70"
# s to wait for /dev/rplidar and /dev/rover_mcu before starting anyway
DEVICE_WAIT=60
EOF
    echo "wrote $CONF"
  else
    echo "kept existing $CONF"
  fi
  sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=cac_rover autonomy stack
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
Environment=HOME=$HOME
ExecStart=/bin/bash $SELF
KillSignal=SIGINT
TimeoutStopSec=20
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable cac_rover.service
  echo "installed $UNIT. Start now: sudo systemctl start cac_rover   logs: journalctl -u cac_rover -f"
  exit 0;;
--uninstall)
  sudo systemctl disable --now cac_rover.service 2>/dev/null || true
  sudo rm -f "$UNIT"; sudo systemctl daemon-reload
  echo "removed $UNIT (settings kept in $CONF)"
  exit 0;;
"") ;;
*) echo "usage: $0 [--install|--uninstall]" >&2; exit 2;;
esac

# --- run the stack ---
ROS_DOMAIN_ID=0; WS=$HOME/cac_ws; LAUNCH_FILE=rover_autonomy.launch.py; LAUNCH_ARGS=""; DEVICE_WAIT=60
# shellcheck disable=SC1090
[ -f "$CONF" ] && source "$CONF"
export ROS_DOMAIN_ID

for dev in /dev/rplidar /dev/rover_mcu; do
  for _ in $(seq "$DEVICE_WAIT"); do [ -e "$dev" ] && break; sleep 1; done
  [ -e "$dev" ] || echo "warning: $dev not found after ${DEVICE_WAIT}s, starting anyway"
done

set +u   # the ROS setup scripts read unset variables
# The installed ROS: jazzy on JetPack 7 (Ubuntu 24.04), humble on JetPack 6. ROS_DISTRO=... in
# the settings file overrides.
if [ -z "${ROS_DISTRO:-}" ]; then
  for d in jazzy humble; do [ -f /opt/ros/$d/setup.bash ] && { ROS_DISTRO=$d; break; }; done
fi
source /opt/ros/${ROS_DISTRO:?no ROS 2 under /opt/ros}/setup.bash
source "$WS/install/setup.bash"
set -u
echo "ros2 launch cac_rover $LAUNCH_FILE $LAUNCH_ARGS (ROS_DOMAIN_ID=$ROS_DOMAIN_ID)"
# shellcheck disable=SC2086
exec ros2 launch cac_rover "$LAUNCH_FILE" $LAUNCH_ARGS
