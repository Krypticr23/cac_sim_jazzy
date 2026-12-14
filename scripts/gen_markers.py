#!/usr/bin/env python3
"""
Generate ArUco marker textures for the starting-zone navigation aids.

Rulebook constraints this encodes:
  * Markers only in valid spots. Not the obstacle zone, not the excavation zone,
    not the berm construction zone, not the arena floor or ceiling, not the
    arena walls (with the single exception of the wall attached to the
    starting zone).
  * All markers must sit within 60 cm of height.
  * Markers only: up to 4 permitted. Markers + beacons: up to 3 markers and
    2 beacons.
  * They go up during the 10 minute setup and come down during takedown.

We use DICT_4X4_50 because a 4x4 dictionary decodes at longer range than 6x6
for the same printed size, which matters across a 9 m arena. Each marker gets a
white quiet-zone border, without which detection is unreliable.

Usage:
    python3 gen_markers.py [--ids 0 1 2 3 4 5 6] [--px 800]

IDs 0-1 are the two competition markers in use (gen_competition.MARKERS; 2 and 3 were
the other two rulebook spots, now unused).
IDs 4-6 are the A/B/C route markers used by the marker-navigation demo, which
is NOT rule-legal (see models/route_markers/model.sdf) and is spawned only when
sim.launch.py is given route_markers:=true.
"""

import argparse
import os

import cv2
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
# Tag families: the texture file is <family>_<id>.png. AprilTag 36h11 is the other
# common choice (stronger error correction, so fewer false IDs; a finer grid, so it
# decodes at shorter range for the same printed size).
FAMILIES = {'aruco': cv2.aruco.DICT_4X4_50, 'apriltag': cv2.aruco.DICT_APRILTAG_36h11}
BORDER_FRACTION = 0.18   # white quiet zone as a fraction of marker side


def draw_marker(aruco_dict, marker_id, px):
    """Render one marker, across the OpenCV 4.7 aruco API rename.

    4.7 renamed drawMarker -> generateImageMarker. Ubuntu 24.04 ships OpenCV
    4.6.0, which only has the old name, so try the new one first and fall back.
    """
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, px)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, px)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(here, "..", "models", "markers", "materials", "textures")

    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--px", type=int, default=800, help="marker side in pixels")
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--family", choices=sorted(FAMILIES), default="aruco",
                    help="aruco = DICT_4X4_50 (default), apriltag = tag36h11")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    aruco_dict = cv2.aruco.getPredefinedDictionary(FAMILIES[args.family])
    border_px = int(args.px * BORDER_FRACTION)

    for marker_id in args.ids:
        img = draw_marker(aruco_dict, marker_id, args.px)
        canvas = np.full(
            (args.px + 2 * border_px, args.px + 2 * border_px), 255, dtype=np.uint8
        )
        canvas[border_px:border_px + args.px, border_px:border_px + args.px] = img

        path = os.path.join(out_dir, f"{args.family}_{marker_id}.png")
        cv2.imwrite(path, canvas)
        print(f"wrote {path}")

    print(
        "\nPrint these at the same physical side length you set in "
        "cac_arena.sdf (default 0.30 m of black, 0.40 m including the border).\n"
        "Keep the printed size and the size you pass to your detector identical, "
        "or every pose estimate is scaled wrong."
    )


if __name__ == "__main__":
    main()
