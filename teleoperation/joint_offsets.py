"""Compensating the xArm's joint zero offsets in Cartesian commands.

The arm's J4 reads about 3.3 deg away from where it really is (xarm/share/camera_report: +3.5 deg from external
cameras; ECHO's scene tags over three replays: +3.25 deg with the tags' own scale freed). The controller computes the
flange from its joints with its own chain, so the real flange is FK(q + offsets) while the controller believes FK(q).

Compensation per tick, from the arm's current joints q: the correction D(q) = FK(q) FK(q + offsets)^-1 (base frame)
maps a true pose to the pose the controller must be given; a target T is sent as D(q) T. When the arm reaches it,
FK(q') = D(q) T, and with q' close to q (one tick of motion) FK(q' + offsets) = T to first order. The correction varies
smoothly with posture, so it stays accurate while the arm moves.

FK is the controller's calibrated chain (calibration/config/xarm7_kinematics_calibrated.json, read from the controller;
0.14 mm RMS against its FK over 102 poses), flange frame, TCP offset 0. Poses are xArm TCP [x, y, z mm, roll, pitch,
yaw rad].
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "calibration" / "config" / "xarm7_kinematics_calibrated.json"
MAX_CORRECTION_MM, MAX_CORRECTION_DEG = 50.0, 6.0


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def tcp_to_T(pose):
    T = np.eye(4); T[:3, :3] = _rpy(*pose[3:6]); T[:3, 3] = np.asarray(pose[:3], float) / 1000
    return T


def T_to_tcp(T):
    from learning.runner_core import matrix_rpy          # the runner's own decomposition (pitch-90 handling)
    return np.concatenate([T[:3, 3] * 1000, matrix_rpy(T[:3, :3])])


def angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


class JointOffsets:
    def __init__(self, offsets_deg, chain: Path = CHAIN):
        self.offsets = np.radians(np.asarray(offsets_deg, float))
        if self.offsets.shape != (7,):
            raise ValueError("joint offsets need 7 values (deg)")
        O = np.asarray(json.loads(Path(chain).read_text())["origins_xyz_rpy_m_rad"], float).reshape(7, 6)
        self.links = []
        for o in O:
            T = np.eye(4); T[:3, :3] = _rpy(*o[3:]); T[:3, 3] = o[:3]; self.links.append(T)

    def fk(self, q_rad):
        T = np.eye(4)
        for L, qi in zip(self.links, q_rad):
            c, s = math.cos(qi), math.sin(qi)
            T = T @ L @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        return T

    def correction(self, q_deg):
        """D(q) = FK(q) FK(q + offsets)^-1, refused beyond MAX_CORRECTION_* (a sign of wrong offsets or joints)."""
        q = np.radians(np.asarray(q_deg, float))
        D = self.fk(q) @ np.linalg.inv(self.fk(q + self.offsets))
        mm, deg = float(np.linalg.norm(D[:3, 3]) * 1000), angle_deg(D[:3, :3])
        if mm > MAX_CORRECTION_MM or deg > MAX_CORRECTION_DEG:
            raise RuntimeError(f"joint-offset correction {mm:.0f} mm / {deg:.1f} deg is beyond "
                               f"{MAX_CORRECTION_MM:g} mm / {MAX_CORRECTION_DEG:g} deg: not sending")
        return D

    def true_tcp(self, q_deg):
        """Where the flange really is at joints q (deg): FK(q + offsets), as an xArm TCP pose."""
        return T_to_tcp(self.fk(np.radians(np.asarray(q_deg, float)) + self.offsets))

    def to_controller(self, pose, q_deg):
        """The pose to give the controller so that the flange really goes to `pose`."""
        return T_to_tcp(self.correction(q_deg) @ tcp_to_T(pose))

    def from_controller(self, pose, q_deg):
        return T_to_tcp(np.linalg.inv(self.correction(q_deg)) @ tcp_to_T(pose))


def parse(text: str | None):
    """--joint-offsets: 7 comma-separated degrees, or "j4=3.3" style pairs."""
    if not text:
        return None
    if "=" in text:
        v = [0.0] * 7
        for part in text.split(","):
            k, x = part.split("=")
            v[int(k.strip().lower().lstrip("j")) - 1] = float(x)
        return v
    v = [float(x) for x in text.split(",")]
    if len(v) != 7:
        raise ValueError("--joint-offsets needs 7 values or jN=deg pairs")
    return v
