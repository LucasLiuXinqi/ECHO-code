"""Joint-offset compensation: a simulated controller that believes FK(q) while the flange is at
FK(q + offsets) still puts the true flange on the target when given the compensated poses (code checks, no arm)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")                              # learning.runner_core (matrix_rpy) imports it
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "teleoperation")]
import joint_offsets as jo  # noqa: E402

OFF = [0, 0, 0, 3.3, 0, 0, 0]


def controller_ik(comp, pose, q_deg, iters=40):
    """The controller: joints near q whose (offset-free) FK is `pose` (damped least squares on the same chain)."""
    T = jo.tcp_to_T(pose)
    q = np.radians(np.asarray(q_deg, float))
    for _ in range(iters):
        F = comp.fk(q)
        e = np.r_[T[:3, 3] - F[:3, 3], 0.5 * (np.cross(F[:3, 0], T[:3, 0]) + np.cross(F[:3, 1], T[:3, 1]) + np.cross(F[:3, 2], T[:3, 2]))]
        J = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7); dq[j] = 1e-6; G = comp.fk(q + dq)
            J[:, j] = np.r_[(G[:3, 3] - F[:3, 3]), 0.5 * (np.cross(F[:3, 0], G[:3, 0]) + np.cross(F[:3, 1], G[:3, 1]) + np.cross(F[:3, 2], G[:3, 2]))] / 1e-6
        q = q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
    return np.degrees(q)


def test_the_true_flange_reaches_the_target_while_tracking():
    comp = jo.JointOffsets(OFF)
    q = np.array([-38.0, 29.0, -1.8, 51.0, 51.0, 109.0, 19.0])
    start = comp.true_tcp(q)
    # a path of true targets: 150 mm forward and 50 mm up, turning 30 deg, over 50 ticks
    errs = []
    for k in range(1, 51):
        T = jo.tcp_to_T(start); T[:3, 3] += np.array([0.0, 0.15, 0.05]) * k / 50
        c, s_ = np.cos(np.radians(30 * k / 50)), np.sin(np.radians(30 * k / 50))
        T[:3, :3] = T[:3, :3] @ np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
        target = jo.T_to_tcp(T)
        q = controller_ik(comp, comp.to_controller(target, q), q)
        true = jo.tcp_to_T(comp.true_tcp(q))
        errs.append((np.linalg.norm(true[:3, 3] - T[:3, 3]) * 1000, jo.angle_deg(true[:3, :3].T @ T[:3, :3])))
    errs = np.array(errs)
    assert errs[:, 0].max() < 0.5 and errs[:, 1].max() < 0.05          # mm, deg: one tick behind at most
    # without compensation the same targets would be several mm off
    q2 = np.array([-38.0, 29.0, -1.8, 51.0, 51.0, 109.0, 19.0])
    q2 = controller_ik(comp, target, q2)
    assert np.linalg.norm(jo.tcp_to_T(comp.true_tcp(q2))[:3, 3] - T[:3, 3]) * 1000 > 5


def test_a_huge_correction_is_refused_and_offsets_parse():
    comp = jo.JointOffsets([0, 0, 0, 30, 0, 0, 0])
    with pytest.raises(RuntimeError):
        comp.correction([-38.0, 29.0, -1.8, 51.0, 51.0, 109.0, 19.0])
    assert jo.parse("j4=3.3") == [0, 0, 0, 3.3, 0, 0, 0] and jo.parse("0,0,0,3.3,0,0,0")[3] == 3.3 and jo.parse(None) is None
