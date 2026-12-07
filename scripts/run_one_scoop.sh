#!/usr/bin/env bash
# One-scoop competition cycle on the 2027 arena, for the video. Run from a
# terminal where ~/cac_ws/install/setup.bash is sourced, AFTER the sim is up and
# the pile is spawned (README "Running it", steps 1-2).
cd "$(dirname "$0")/.." && exec python3 -u scripts/competition_mission.py --model cac_bot --scoops 1 --cycles 1 "$@"
