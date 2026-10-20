#!/usr/bin/env python3
"""
Emit models/route_markers/model.sdf for the A -> B -> C marker route, and check
that route against the obstacles actually present in the world.

The route lives in config/route.yaml. This script turns each waypoint into a
marker planted `standoff` metres beyond it along the approach heading and
rotated to face back down that heading, so a rover that stops `standoff` from
the plate is standing on the waypoint.

Why a generator rather than hand-written SDF: the marker pose is a function of
the waypoint AND of the leg that approaches it, so moving one waypoint silently
invalidates the aim of the next marker. Deriving both from one file removes
that class of mistake.

The clearance table is the part worth reading. It measures every leg against
the boulders and the support column parsed out of worlds/cac_arena.sdf and the
craters recomputed from gen_terrain, inflated by the rover's half-width. The
obstacle layout is meant to be re-randomised before each test run, so re-run
this after every `gen_terrain.py --seed N` or boulder move and confirm the
slacks are still positive.

Usage:
    python3 gen_route_markers.py [--seed 0] [--check-only]
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET

import yaml

from gen_terrain import build_terrain

# Marker stand geometry. Kept identical to the competition markers in
# cac_arena.sdf so the detector sees the same target either way.
GRADE = 0.35                 # nominal sand grade in world Z, metres
PLATE = 0.40                 # plate side (0.30 m of black plus quiet zone)
PLATE_T = 0.02
CENTRE_ABOVE_GRADE = 0.40    # plate top lands exactly 0.60 m above grade
POST_R = 0.03
# Minimum clear distance between a route plate and a competition marker
# plate, edge to edge, so neither can cover the other from any approach.
PLATE_GAP = 0.10
# The post stands behind the plate, touching its back face. Centred, the 0.06 m
# post stood proud of the 0.02 m plate and ran up the tag face over the black
# border, so the detector never found a single marker.
POST_X = -(PLATE_T / 2 + POST_R)

# Rover footprint, from urdf/rover.urdf.xacro: track 0.74 m, so 0.37 m of
# half-width, plus a margin for heading error on an open-loop leg.
ROVER_HALF_WIDTH = 0.37
CLEARANCE_MARGIN = 0.15


def load_route(path):
    with open(path) as fh:
        params = yaml.safe_load(fh)["/**"]["ros__parameters"]
    return params


def world_obstacles(world_path, seed):
    """Every circular keep-out in the arena: boulders, column, craters.

    Boulders and the column are parsed from the world so this cannot drift out
    of step with what Gazebo actually loads. Craters are not in the world file
    at all -- they are baked into the heightmap -- so they come back from
    gen_terrain with the same seed that produced terrain.png.
    """
    obstacles = []
    root = ET.parse(world_path).getroot()
    for model in root.iter("model"):
        name = model.get("name", "")
        if not (name.startswith("boulder") or name == "support_column"):
            continue
        px, py = (float(v) for v in model.findtext("pose").split()[:2])
        radius = 0.0
        for geom in model.iter("geometry"):
            if geom.find("sphere") is not None:
                radius = max(radius, float(geom.findtext("sphere/radius")))
            elif geom.find("cylinder") is not None:
                radius = max(radius, float(geom.findtext("cylinder/radius")))
            elif geom.find("box") is not None:
                sx, sy, _ = (float(v) for v in geom.findtext("box/size").split())
                # Yaw-agnostic bound: the box can present its diagonal.
                radius = max(radius, 0.5 * math.hypot(sx, sy))
        obstacles.append((px, py, radius, name))

    _, craters = build_terrain(seed)
    for i, (cx, cy, r, _depth) in enumerate(craters):
        obstacles.append((cx, cy, r, f"crater_{i + 1}"))
    return obstacles


def world_markers(world_path):
    """(x, y, name) of the competition marker stands baked into the world."""
    root = ET.parse(world_path).getroot()
    out = []
    for model in root.iter("model"):
        name = model.get("name", "")
        if name.startswith("marker_"):
            px, py = (float(v) for v in model.findtext("pose").split()[:2])
            out.append((px, py, name))
    return out


def segment_clearance(p, q, obstacles):
    """Tightest (slack, name, distance) over a straight leg from p to q."""
    px, py = p
    dx, dy = q[0] - px, q[1] - py
    length_sq = max(dx * dx + dy * dy, 1e-12)
    worst = None
    for ox, oy, radius, name in obstacles:
        t = max(0.0, min(1.0, ((ox - px) * dx + (oy - py) * dy) / length_sq))
        dist = math.hypot(px + t * dx - ox, py + t * dy - oy)
        slack = dist - (radius + ROVER_HALF_WIDTH + CLEARANCE_MARGIN)
        if worst is None or slack < worst[0]:
            worst = (slack, name, dist)
    return worst


def marker_poses(params):
    """(id, name, waypoint, plate x, plate y, yaw) for each leg of the route."""
    ids = params["route_ids"]
    names = params["route_names"]
    xs, ys = params["waypoints_x"], params["waypoints_y"]
    standoff = params["standoff"]

    out = []
    prev = (params["start_x"], params["start_y"])
    for mid, name, wx, wy in zip(ids, names, xs, ys):
        heading = math.atan2(wy - prev[1], wx - prev[0])
        # Plant the plate beyond the waypoint, facing back at the approach.
        mx = wx + standoff * math.cos(heading)
        my = wy + standoff * math.sin(heading)
        yaw = math.atan2(-math.sin(heading), -math.cos(heading))
        out.append((mid, name, (wx, wy), mx, my, yaw))
        prev = (wx, wy)
    return out


def link_sdf(mid, name, mx, my, yaw, waypoint):
    plate_z = GRADE + CENTRE_ABOVE_GRADE
    post_len = plate_z
    return f"""
    <!-- Waypoint {name} at ({waypoint[0]:.2f}, {waypoint[1]:.2f}); tag {mid} planted beyond it,
         facing back down the approach. -->
    <link name="marker_{mid}">
      <pose>{mx:.4f} {my:.4f} 0 0 0 {yaw:.4f}</pose>
      <collision name="post_collision">
        <pose>{POST_X:.4f} 0 {post_len / 2:.4f} 0 0 0</pose>
        <geometry><cylinder><radius>{POST_R}</radius><length>{post_len:.4f}</length></cylinder></geometry>
      </collision>
      <visual name="post_visual">
        <pose>{POST_X:.4f} 0 {post_len / 2:.4f} 0 0 0</pose>
        <geometry><cylinder><radius>{POST_R}</radius><length>{post_len:.4f}</length></cylinder></geometry>
        <material>
          <ambient>0.18 0.18 0.20 1</ambient>
          <diffuse>0.28 0.28 0.30 1</diffuse>
        </material>
      </visual>
      <collision name="plate_collision">
        <pose>0 0 {plate_z:.4f} 0 0 0</pose>
        <geometry><box><size>{PLATE_T} {PLATE} {PLATE}</size></box></geometry>
      </collision>
      <visual name="plate_visual">
        <pose>0 0 {plate_z:.4f} 0 0 0</pose>
        <geometry><box><size>{PLATE_T} {PLATE} {PLATE}</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>model://markers/materials/textures/aruco_{mid}.png</albedo_map>
            <metalness>0.0</metalness>
            <roughness>0.9</roughness>
          </metal></pbr>
        </material>
      </visual>
    </link>
"""


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = os.path.dirname(here)

    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="terrain seed, so crater positions match terrain.png")
    ap.add_argument("--route", default=os.path.join(pkg, "config", "route.yaml"))
    ap.add_argument("--world", default=os.path.join(pkg, "worlds", "cac_arena.sdf"))
    ap.add_argument("--out", default=os.path.join(pkg, "models", "route_markers", "model.sdf"))
    ap.add_argument("--check-only", action="store_true",
                    help="print the clearance table without writing the model")
    args = ap.parse_args()

    params = load_route(args.route)
    obstacles = world_obstacles(args.world, args.seed)
    markers = marker_poses(params)

    # ---- clearance report ---------------------------------------------------
    print(f"Route legs, checked against {len(obstacles)} obstacles "
          f"(rover half-width {ROVER_HALF_WIDTH} m + {CLEARANCE_MARGIN} m margin):\n")
    leg_start = (params["start_x"], params["start_y"])
    failures = 0
    for _mid, name, waypoint, _mx, _my, _yaw in markers:
        slack, obs, dist = segment_clearance(leg_start, waypoint, obstacles)
        verdict = "ok" if slack > 0 else "BLOCKED"
        print(f"  ({leg_start[0]:.2f}, {leg_start[1]:.2f}) -> {name} "
              f"({waypoint[0]:.2f}, {waypoint[1]:.2f})  "
              f"len {math.dist(leg_start, waypoint):.2f} m   "
              f"nearest {obs} at {dist:.2f} m, slack {slack:+.2f} m   {verdict}")
        failures += slack <= 0
        leg_start = waypoint

    # A plate planted next to a competition marker can hide behind it: with
    # standoff 1.00, C landed 5 cm behind marker_3 with the plates overlapping
    # sideways, the border of tag 6 was covered, and it was never detected.
    # Can the rover actually SEE the first marker from where it starts? Nothing
    # else checks this, and getting it wrong does not look like a geometry bug:
    # the mission simply never leaves SEARCH, and this chassis walks metres while
    # turning, so it reads as a drifting rover rather than a route that was never
    # visible in the first place.
    CAM_HFOV_HALF = math.degrees(0.98)
    sx, sy = params["start_x"], params["start_y"]
    ax, ay = params["waypoints_x"][0], params["waypoints_y"][0]
    first = math.degrees(math.atan2(ay - sy, ax - sx))
    print(f"\nFirst marker visibility from the start pose ({sx:.2f}, {sy:.2f}):")
    print(f"  bearing to waypoint A is {first:+.1f} deg; the camera sees "
          f"+-{CAM_HFOV_HALF:.1f} deg")
    if abs(first) > CAM_HFOV_HALF:
        print(f"  OUT OF FRAME at spawn yaw 0. Spawn the rover facing it: "
              f"yaw:={math.radians(first):.3f}")
    else:
        print("  in frame at spawn yaw 0   ok")

    print("\nMarker plates:")
    wall = world_markers(args.world)
    for mid, name, _wp, mx, my, yaw in markers:
        gap, near = min((math.hypot(mx - wx, my - wy) - PLATE, wn) for wx, wy, wn in wall)
        verdict = "ok" if gap > PLATE_GAP else "OCCLUDED"
        print(f"  {name}: id {mid} at ({mx:.3f}, {my:.3f}), yaw {math.degrees(yaw):+.1f} deg   "
              f"nearest {near}, gap {gap:+.2f} m   {verdict}")
        failures += gap <= PLATE_GAP

    if failures:
        print(f"\n{failures} leg(s) or plate(s) failed: a leg passes within the rover's "
              "footprint of an obstacle, or a plate sits against a competition marker. "
              "Move the waypoint or re-randomise the layout before running.")

    if args.check_only:
        return

    body = "".join(link_sdf(mid, name, mx, my, yaw, wp)
                   for mid, name, wp, mx, my, yaw in markers)
    sdf = f"""<?xml version="1.0" ?>
<!--
  GENERATED FILE. Do not edit.
  Produced by scripts/gen_route_markers.py from config/route.yaml.

  Three ArUco marker stands marking the A -> B -> C demo route. Spawned into
  the world at runtime by sim.launch.py when route_markers:=true, so that
  cac_arena.sdf keeps exactly the four rule-legal starting-zone markers and
  nothing else. This model is NOT rule-legal: CAC 2026 allows four markers
  total, all on the starting-zone perimeter.

  One static model with three links rather than three models, because
  `ros_gz_sim create -file` spawns exactly one model per call.
-->
<sdf version="1.9">
  <model name="route_markers">
    <static>true</static>
{body}  </model>
</sdf>
"""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(sdf)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
