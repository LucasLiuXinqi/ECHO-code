"""tag_poses: tag map and camera poses from synthetic tag sightings through a known fisheye (code checks, no camera)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import tag_poses as tp  # noqa: E402

K = np.array([[300.0, 0, 326], [0, 300.0, 240], [0, 0, 1]])
D = np.array([-0.19, 0.036, -0.024, 0.009]).reshape(4, 1)
SIZE = 0.06


def scene():
    """Five tags: four flat on a table (z up), one upright; poses in the world."""
    def flat(x, y):
        return tp.to_T(np.eye(3), [x, y, 0])
    up = tp.to_T(tp.rodrigues([np.pi / 2, 0, 0]), [0.1, 0.55, 0.08])
    return {0: flat(0, 0.25), 1: flat(0.18, 0.25), 2: flat(0, 0.42), 3: flat(0.18, 0.42), 4: up}


def camera_at(pos, look):
    """World pose of a camera at pos looking at look (z forward, y down)."""
    z = np.array(look, float) - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return tp.to_T(np.c_[x, y, z], pos)


def sight(T_w_cam, tags, noise=0.0, rng=None):
    out = {}
    for i, T_w_tag in tags.items():
        P = (tp.inv(T_w_cam) @ T_w_tag @ np.c_[tp.tag_corners(SIZE), np.ones(4)].T).T[:, :3]
        if (P[:, 2] < 0.05).any():
            continue
        n = P[:, :2] / P[:, 2:3]
        px = cv2.fisheye.distortPoints(n.reshape(1, -1, 2), K, D)
        px = px.reshape(-1, 2) + (rng.normal(0, noise, (4, 2)) if noise else 0)
        if ((px < 0) | (px > [640, 400])).any():
            continue
        out[i] = tp.normalise(px, K, D)
    return out


def test_map_and_camera_poses_recover_the_scene():
    rng = np.random.default_rng(0)
    tags = scene()
    cams = [camera_at(np.array([0.09 + dx, -0.05 + dy, 0.25 + dz]), [0.09, 0.4, 0.0])
            for dx, dy, dz in rng.uniform(-0.08, 0.08, (40, 3))]
    sightings = [sight(T, tags, 0.3, rng) for T in cams]
    per_frame = []
    for s in sightings:                                   # as the map mode: clear single-tag poses only
        got = {}
        for i, n in s.items():
            T, clear = tp.tag_in_camera(n, SIZE, 300.0, with_ambiguity=True)
            if T is not None and clear:
                got[i] = T
        per_frame.append(got)
    tag_map, rep = tp.build_map(per_frame)
    assert not rep["unmapped"] and len(tag_map) == 5
    ref = rep["reference"]
    W = tags[ref]                                         # world pose of the map frame
    for i, T in tag_map.items():                          # every tag where it is, to a few mm and about a degree
        true = tp.inv(W) @ tags[i]
        dp, dr = np.linalg.norm(T[:3, 3] - true[:3, 3]), tp.angle_deg(T[:3, :3].T @ true[:3, :3])
        print(f"tag {i}: {dp * 1000:.1f} mm, {dr:.2f} deg")
        # flat tags, seen often and close: 4 mm, 1 deg; the upright one (id 4), far and in few frames: 12 mm, 2 deg
        assert (dp < 0.004 and dr < 1.0) if i != 4 else (dp < 0.012 and dr < 2.0)
    for T_w_cam, s in zip(cams[:10], sightings[:10]):
        T_m_cam, rms, used = tp.camera_in_map(s, tag_map, SIZE, 300.0)
        true = tp.inv(W) @ T_w_cam
        assert np.linalg.norm(T_m_cam[:3, 3] - true[:3, 3]) < 0.005 and tp.angle_deg(T_m_cam[:3, :3].T @ true[:3, :3]) < 0.7
        assert rms < 1.5 and len(used) >= 2


def test_mean_pose_is_a_rotation():
    Ts = [tp.to_T(tp.rodrigues([0.1, 0, 0.02 * k]), [k, 0, 0]) for k in range(5)]
    R = tp.mean_pose(Ts)[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
