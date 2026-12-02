#!/bin/bash
# One-time setup of a LAPTOP as the rover's computer (instead of the Jetson).
#
#   bash scripts/laptop_setup.sh
#
# Plug in the ESP32 and the RPLidar first, so the script can check the links.
# Safe to re-run. Needs sudo; log out and back in afterwards (dialout group).
set -euo pipefail

echo "== serial access: add $USER to dialout"
sudo usermod -aG dialout "$USER"

echo "== remove brltty (Ubuntu's braille daemon claims CH340/CH9102 USB-serial chips, so the ESP32 port vanishes)"
sudo apt-get remove -y brltty || true

echo "== do not suspend when the lid closes (the rover would lose its computer mid-run)"
sudo mkdir -p /etc/systemd/logind.conf.d
printf '[Login]\nHandleLidSwitch=ignore\nHandleLidSwitchExternalPower=ignore\nHandleLidSwitchDocked=ignore\n' \
  | sudo tee /etc/systemd/logind.conf.d/90-rover-lid.conf >/dev/null
# no auto-suspend on idle either (GNOME); harmless elsewhere
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 'nothing' 2>/dev/null || true
gsettings set org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 'nothing' 2>/dev/null || true
gsettings set org.gnome.desktop.session idle-delay 0 2>/dev/null || true

echo "== udev links: /dev/rplidar (CP2102, 10c4:ea60) and /dev/rover_mcu (CH340 1a86:7523, CH9102 1a86:55d4)"
cat <<'RULES' | sudo tee /etc/udev/rules.d/99-rplidar.rules >/dev/null
KERNEL=="ttyUSB*", ATTRS{idVendor}=="10c4", ATTRS{idProduct}=="ea60", MODE:="0666", SYMLINK+="rplidar"
RULES
cat <<'RULES' | sudo tee /etc/udev/rules.d/99-rover-mcu.rules >/dev/null
KERNEL=="ttyUSB*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE:="0666", SYMLINK+="rover_mcu"
KERNEL=="ttyACM*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d4", MODE:="0666", SYMLINK+="rover_mcu"
KERNEL=="ttyUSB*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d4", MODE:="0666", SYMLINK+="rover_mcu"
RULES
sudo udevadm control --reload-rules && sudo udevadm trigger
# USB autosuspend can drop the lidar/RealSense on battery
echo -1 | sudo tee /sys/module/usbcore/parameters/autosuspend >/dev/null || true
sleep 1

echo "== check"
ls -l /dev/rplidar /dev/rover_mcu 2>&1 || true
n=$(lsusb | grep -c '10c4:ea60' || true)
if [ "$n" -gt 1 ]; then
  echo "!! $n CP2102 devices: the ESP32 has the same USB chip as the RPLidar, so /dev/rplidar"
  echo "!! is ambiguous. Launch with the by-id paths instead:"
  ls -l /dev/serial/by-id/ 2>/dev/null || true
fi
[ -e /dev/rover_mcu ] || { echo "!! no /dev/rover_mcu: plug the ESP32 in, or its chip is not CH340/CH9102:"; \
  lsusb | grep -iv 'hub\|root'; echo "!! use mcu_port:=/dev/serial/by-id/... (ls /dev/serial/by-id/)"; }
echo "== done. LOG OUT AND BACK IN for the dialout group."
