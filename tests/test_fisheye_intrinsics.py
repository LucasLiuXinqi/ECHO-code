"""Fisheye intrinsics fit. Code checks on synthetic corners, no camera."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import fisheye_intrinsics as fi  # noqa: E402

K_TRUE = np.array([[330.0, 0, 642.0], [0, 331.0, 398.0], [0, 0, 1]])
D_TRUE = np.array([0.05, -0.02, 0.004, -0.001])


def synthetic_frames(n=30, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    board = fi.make_board()
    obj = board.getChessboardCorners().astype(np.float64)
    centre = obj.mean(0)
    frames = []
    while len(frames) < n:
        rvec = rng.normal(0, 0.5, 3)
        R, _ = cv2.Rodrigues(rvec)
        t = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), rng.uniform(0.18, 0.45)]) - R @ centre
        cam = (R @ obj.T).T + t
        if (cam[:, 2] <= 0.02).any():
            continue
        img, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, t, K_TRUE, D_TRUE.reshape(4, 1))
        img = img.reshape(-1, 2) + rng.normal(0, noise, (len(obj), 2))
        ok = (img[:, 0] > 0) & (img[:, 0] < fi.FULL[0]) & (img[:, 1] > 0) & (img[:, 1] < fi.FULL[1])
        theta = np.arccos(np.clip(cam[:, 2] / np.linalg.norm(cam, axis=1), -1, 1))
        ok &= theta < np.radians(95)
        if ok.sum() >= 12:
            frames.append((np.nonzero(ok)[0], img[ok]))
    return board, frames


def test_fit_recovers_a_known_lens():
    board, frames = synthetic_frames()
    r = fi.fit(frames, board)
    assert r["rms"] < 0.5
    assert abs(r["K"][0, 0] - K_TRUE[0, 0]) < 2 and abs(r["K"][0, 2] - K_TRUE[0, 2]) < 2 and abs(r["K"][1, 2] - K_TRUE[1, 2]) < 2


def test_a_bad_frame_is_dropped():
    board, frames = synthetic_frames()
    ids, c = frames[3]
    frames[3] = (ids, c + np.random.default_rng(1).normal(0, 15, c.shape))
    r = fi.fit(frames, board)
    assert 3 in r["dropped"] and r["rms"] < 0.5


def test_the_same_board_place_is_not_kept_twice():
    ids, c = np.arange(20), np.random.default_rng(0).uniform(100, 700, (20, 2))
    assert not fi.is_new(ids, c + 5, [(ids, c)], 40)
    assert fi.is_new(ids, c + 80, [(ids, c)], 40)


def test_coverage_counts_corners_per_cell_and_the_circle_mask():
    grid = fi.coverage([(np.arange(2), np.array([[10.0, 10.0], [1270.0, 790.0]]))])
    assert grid[0, 0] == 1 and grid[-1, -1] == 1 and grid.sum() == 2
    inside = fi.circle_cells(dict(cx=640, cy=400, r=300))
    assert inside[6, 10] and not inside[0, 0]


def test_half_resolution_matches_the_decoders_reduction():
    Kh = fi.half_resolution(K_TRUE)
    assert Kh[0, 0] == 165 and Kh[0, 2] == (642 + 0.5) / 2 - 0.5
