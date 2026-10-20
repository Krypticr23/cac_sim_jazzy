#!/usr/bin/env bash
# One full evaluation run: headless sim + RTAB-Map + coverage tour + scoring.
#
#     scripts/run_tour.sh <run_name> <odom_linear_variance>
#     scripts/run_tour.sh baseline_c 0.001
#     scripts/run_tour.sh var0025c   0.0025
#
# Everything lands in ~/cac_runs/<run_name>/: logs, ground-truth track, map
# snapshot, the RTAB-Map database, and summary.txt.
#
# NOTE ON `set -e` AND `set -u`. We use `set -e` but deliberately NOT `set -u`.
# /opt/ros/jazzy/setup.bash expands AMENT_TRACE_SETUP_FILES unguarded, so under
# `set -u` the shell exits the moment it sources ROS -- and if that source is
# redirected to /dev/null, the error vanishes with it. That cost one
# orchestration run that produced a 0-byte log and no processes.
#
# NOTE ON KILLING. `pkill -f` does not reliably kill Gazebo/ROS on this machine
# AND its pattern matches this script's own command line, so it kills the
# script running it. Everything here is killed by exact recorded PID.
#
# NOTE ON ISOLATION. Each run gets its own GZ_PARTITION. Two servers on world
# cac_arena otherwise collide on /world/cac_arena/... topics and silently
# corrupt each other's readings, which is unfixable after the fact.

set -eo pipefail

NAME="${1:?usage: run_tour.sh <run_name> <odom_linear_variance>}"
VAR="${2:?usage: run_tour.sh <run_name> <odom_linear_variance>}"

WS=~/cac_ws
PKG_SRC="$WS/src/cac_sim_jazzy"
OUT=~/cac_runs/"$NAME"
export GZ_PARTITION="cac_${NAME}_$$"

rm -rf "$OUT"; mkdir -p "$OUT"
echo "run        : $NAME"
echo "variance   : $VAR"
echo "output     : $OUT"
echo "partition  : $GZ_PARTITION"
echo

source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"

SIM_PID=""; RTAB_PID=""
cleanup() {
  echo
  echo "--- shutting down (by exact PID) ---"
  for parent in $RTAB_PID $SIM_PID; do
    [ -n "$parent" ] || continue
    for child in $(pgrep -P "$parent" 2>/dev/null); do kill "$child" 2>/dev/null || true; done
    kill "$parent" 2>/dev/null || true
  done
  sleep 4
  for parent in $RTAB_PID $SIM_PID; do
    [ -n "$parent" ] || continue
    for child in $(pgrep -P "$parent" 2>/dev/null); do kill -9 "$child" 2>/dev/null || true; done
    kill -9 "$parent" 2>/dev/null || true
  done
  sleep 1
}
trap cleanup EXIT

# ---- 1. sim, headless ------------------------------------------------------
echo "[1/6] launching sim (headless)"
ros2 launch cac_sim sim.launch.py gui:=false > "$OUT/sim.log" 2>&1 &
SIM_PID=$!

# Wait on ground truth actually publishing, not on a fixed sleep: startup time
# varies and a short sleep silently produces a run with no rover in it.
for i in $(seq 1 60); do
  timeout 5 ros2 topic echo /ground_truth/pose --once > "$OUT/spawn.txt" 2>/dev/null && break
  sleep 2
done
if [ ! -s "$OUT/spawn.txt" ]; then echo "FAILED: no /ground_truth/pose"; exit 1; fi
echo "      spawn: $(grep -A3 translation "$OUT/spawn.txt" | grep -E '^\s+[xyz]:' | tr -d ' \n')"

# ---- 2. RTAB-Map -----------------------------------------------------------
echo "[2/6] launching RTAB-Map (odom_linear_variance:=$VAR, viz off)"
ros2 launch cac_sim rtabmap.launch.py viz:=false \
     odom_linear_variance:="$VAR" > "$OUT/rtabmap.log" 2>&1 &
RTAB_PID=$!

for i in $(seq 1 60); do
  timeout 5 ros2 node list > "$OUT/nodes.txt" 2>/dev/null || true
  if grep -q '/rtabmap' "$OUT/nodes.txt" 2>/dev/null && \
     grep -q '/ekf_odom' "$OUT/nodes.txt" 2>/dev/null; then break; fi
  sleep 2
done
if ! grep -q '/rtabmap' "$OUT/nodes.txt" 2>/dev/null; then echo "FAILED: rtabmap not up"; exit 1; fi
echo "      nodes up: $(tr '\n' ' ' < "$OUT/nodes.txt")"
sleep 5   # let the graph take its first node before the rover moves

# ---- 3. the tour -----------------------------------------------------------
echo "[3/6] driving the coverage tour"
python3 "$PKG_SRC/scripts/mapping_tour.py" --track "$OUT/track.csv" \
        > "$OUT/tour.log" 2>&1 || echo "      (tour exited non-zero)"
tail -6 "$OUT/tour.log" | sed 's/^/      /'

# ---- 4. simultaneous end-of-tour poses -------------------------------------
echo "[4/6] sampling end-of-tour poses"
python3 "$PKG_SRC/scripts/pose_sample.py" --out "$OUT/poses.txt" \
        > "$OUT/poses.log" 2>&1 || true
sed 's/^/      /' "$OUT/poses.txt" 2>/dev/null || echo "      (pose sample failed)"

# ---- 5. map coverage -------------------------------------------------------
echo "[5/6] scoring map coverage"
python3 "$PKG_SRC/scripts/map_snapshot.py" --out "$OUT/map" --track "$OUT/track.csv" \
        > "$OUT/map.log" 2>&1 || echo "      (map_snapshot exited non-zero)"
grep -iE 'inside|outside|observed|%' "$OUT/map.log" | sed 's/^/      /' || true

# ---- 6. loop closures, from the DATABASE not the logs ----------------------
# Accepted closures are not printed by rtabmap, so grepping the log undercounts
# them -- a 2026-09-19 entry claimed "0 accepted" on exactly that mistake. The
# Link table is the ground truth: type 1 is a loop closure. Self-links from the
# parked rover before and after the tour inflate the raw count, so they are
# reported separately from the ones that actually link distinct nodes.
echo "[6/6] counting loop closures from the database"
DB=~/.ros/rtabmap.db
if [ -f "$DB" ]; then
  cp "$DB" "$OUT/rtabmap.db"
  python3 - "$OUT/rtabmap.db" > "$OUT/closures.txt" 2>&1 <<'PY' || true
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
cur = db.cursor()
cur.execute("SELECT from_id, to_id FROM Link WHERE type = 1")
rows = cur.fetchall()
self_links = [r for r in rows if r[0] == r[1]]
real = [r for r in rows if r[0] != r[1]]
cur.execute("SELECT COUNT(*) FROM Node")
print(f"graph nodes        : {cur.fetchone()[0]}")
print(f"loop closures total: {len(rows)}")
print(f"  self-links       : {len(self_links)}  (parked rover closing on itself)")
print(f"  distinct-node    : {len(real)}")
for a, b in real[:20]:
    print(f"    {a} -> {b}")
PY
  sed 's/^/      /' "$OUT/closures.txt"
else
  echo "      no database at $DB"
fi

# rejection tallies from the log, which DO get printed
VIS_REJ=$(grep -c 'inliers' "$OUT/rtabmap.log" 2>/dev/null || echo 0)
echo "      visual rejection lines: $VIS_REJ"

# ---- summary ---------------------------------------------------------------
{
  echo "run         : $NAME"
  echo "variance    : $VAR"
  echo "date        : $(date -Is)"
  echo
  echo "--- tour ---"
  grep -E 'tour finished|waypoints reached' "$OUT/tour.log" 2>/dev/null || echo "(tour log incomplete)"
  grep -E '^  (stuck|hazard|timeout)' "$OUT/tour.log" 2>/dev/null || true
  echo
  echo "--- end-of-tour poses ---"
  cat "$OUT/poses.txt" 2>/dev/null || echo "(none)"
  echo
  echo "--- map coverage ---"
  grep -iE 'inside|outside|observed' "$OUT/map.log" 2>/dev/null || echo "(none)"
  echo
  echo "--- loop closures ---"
  cat "$OUT/closures.txt" 2>/dev/null || echo "(none)"
  echo "visual rejection lines: $VIS_REJ"
} > "$OUT/summary.txt"

echo
echo "=== summary written to $OUT/summary.txt ==="
