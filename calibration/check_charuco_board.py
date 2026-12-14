#!/usr/bin/env python3
"""Inspect a recorded ChArUco target before fitting any camera calibration.

Checks modern and legacy even-row layouts. DICT_5X5_1000 contains the marker
patterns in OpenCV's smaller standard 5x5 dictionaries. Dimensions are nominal
until measured on the physical print; detection alone cannot verify scale.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def make_board(squares_x, squares_y, square_m, marker_m, legacy=False):
    if min(squares_x, squares_y) < 2 or not 0 < marker_m < square_m:
        raise ValueError("need at least 2x2 squares and 0 < marker size < square size")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_m, marker_m, dictionary)
    board.setLegacyPattern(legacy)
    return board


def detect(image, board):
    corners, ids, marker_corners, marker_ids = cv2.aruco.CharucoDetector(board).detectBoard(image)
    return corners, ids, marker_corners, marker_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="completed visio_to_stereo export")
    parser.add_argument("output", type=Path, help="new report/overlay directory")
    parser.add_argument("--squares-x", type=int, default=9)
    parser.add_argument("--squares-y", type=int, default=12)
    parser.add_argument("--square-mm", type=float, default=30)
    parser.add_argument("--marker-mm", type=float, default=22)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if (args.dataset / "INCOMPLETE").exists():
        parser.error("dataset export is incomplete")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    with (args.dataset / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    if not pairs:
        parser.error("dataset has no stereo pairs")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(source_sha256=manifest["source_sha256"],
                  dictionary="DICT_5X5_1000 (superset for detection)",
                  nominal_square_mm=args.square_mm, nominal_marker_mm=args.marker_mm,
                  physical_scale_verified=False, layouts={})
    indices = np.unique(np.linspace(0, len(pairs) - 1, min(args.samples, len(pairs)), dtype=int))
    # The board generator may call its row count its width. Inspect both layouts
    # rather than silently assigning corner IDs from the wrong model.
    for sx, sy in dict.fromkeys(((args.squares_x, args.squares_y), (args.squares_y, args.squares_x))):
        for legacy in (False, True):
            name = f"{sx}x{sy}_{'legacy' if legacy else 'modern'}"
            board = make_board(sx, sy, args.square_mm / 1000, args.marker_mm / 1000, legacy)
            rows = []
            for idx in indices:
                pair = pairs[idx]
                row = dict(sequence=int(pair["sequence"]), timestamp_ns=int(pair["timestamp_ns"]))
                common = None
                for side in ("left", "right"):
                    image = cv2.imread(str(args.dataset / pair[side]), cv2.IMREAD_GRAYSCALE)
                    if image is None:
                        raise ValueError(f"missing {side} image")
                    corners, ids, mc, mi = detect(image, board)
                    id_set = set() if ids is None else set(map(int, ids.ravel()))
                    common = id_set if common is None else common & id_set
                    row[side] = dict(charuco_corners=len(id_set), marker_ids=[] if mi is None else mi.ravel().tolist())
                    if idx == indices[0]:
                        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                        if mi is not None:
                            cv2.aruco.drawDetectedMarkers(overlay, mc, mi)
                        if ids is not None:
                            cv2.aruco.drawDetectedCornersCharuco(overlay, corners, ids)
                        if not cv2.imwrite(str(args.output / f"{name}_{side}.jpg"), overlay):
                            raise OSError("failed to save detection overlay")
                row["common_corner_ids"] = sorted(common)
                rows.append(row)
            report["layouts"][name] = rows
    (args.output / "detection.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, rows in report["layouts"].items():
        counts = [len(row["common_corner_ids"]) for row in rows]
        print(f"{name}: shared stereo corners per sampled pair: {counts}")
    print("Inspect overlays and confirm physical dimensions before calibration.")


if __name__ == "__main__":
    main()
