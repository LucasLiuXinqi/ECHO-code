"""Pose math for the training pipeline; numpy only.

A pose vector is 9 numbers: position (3) and the first two columns of the rotation matrix (the
continuous "6D" rotation of Zhou et al. 2019). Policies see poses relative to the current TCP:
T_rel = T_cur^-1 T, so a chunk means the same in teleop data (robot base frame) and glove data
(a SLAM map frame that differs per episode). `compose` is the inverse used at execution.
"""
from __future__ import annotations

import numpy as np


def mat_from_pose9(p: np.ndarray) -> np.ndarray:
    """(..., 9) -> (..., 4, 4); the two rotation columns are re-orthonormalised (Gram-Schmidt)."""
    p = np.asarray(p, float)
    a, b = p[..., 3:6], p[..., 6:9]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    z = np.cross(x, y)
    T = np.zeros(p.shape[:-1] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2], T[..., :3, 3] = x, y, z, p[..., :3]
    T[..., 3, 3] = 1
    return T


def pose9_from_mat(T: np.ndarray) -> np.ndarray:
    """(..., 4, 4) -> (..., 9)."""
    T = np.asarray(T, float)
    return np.concatenate([T[..., :3, 3], T[..., :3, 0], T[..., :3, 1]], axis=-1)


def invert(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, float)
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    out[..., :3, :3] = np.swapaxes(R, -1, -2)
    out[..., :3, 3] = -np.einsum("...ji,...j->...i", R, t)
    out[..., 3, 3] = 1
    return out


def relative(T_ref: np.ndarray, T: np.ndarray) -> np.ndarray:
    """T expressed in the frame of T_ref (broadcasts over leading axes)."""
    return invert(T_ref) @ T


def compose(T_ref: np.ndarray, T_rel: np.ndarray) -> np.ndarray:
    """Inverse of `relative`: back to the frame T_ref lives in."""
    return np.asarray(T_ref, float) @ np.asarray(T_rel, float)


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Angle of rotation matrices (..., 3, 3), degrees."""
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 4) unit quaternions (w, x, y, z), w >= 0."""
    R = np.asarray(R, float)
    m = R.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1) * 2
            q[i] = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(r)))
            j, l = (k + 1) % 3, (k + 2) % 3
            s = np.sqrt(1 + r[k, k] - r[j, j] - r[l, l]) * 2
            v = np.empty(3)
            v[k] = s / 4
            v[j] = (r[j, k] + r[k, j]) / s
            v[l] = (r[l, k] + r[k, l]) / s
            q[i] = [(r[l, j] - r[j, l]) / s, *v]
    q *= np.where(q[:, :1] < 0, -1, 1)
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).reshape(R.shape[:-2] + (4,))


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def interpolate_poses(t_query: np.ndarray, t: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Poses at `t_query` from a sorted track (t, T (N, 4, 4)): linear position, slerp rotation.
    Queries outside the track take the end pose; callers check coverage themselves."""
    t_query = np.asarray(t_query, float)
    t = np.asarray(t, float)
    idx = np.clip(np.searchsorted(t, t_query, side="right") - 1, 0, len(t) - 2)
    span = np.maximum(t[idx + 1] - t[idx], 1e-12)
    a = np.clip((t_query - t[idx]) / span, 0, 1)
    q = quat_from_mat(T[:, :3, :3])
    q0, q1 = q[idx], q[idx + 1]
    dot = (q0 * q1).sum(-1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1, 1))
    small = theta < 1e-6
    sin = np.where(small, 1, np.sin(theta))
    w0 = np.where(small, 1 - a, np.sin((1 - a) * theta) / sin)
    w1 = np.where(small, a, np.sin(a * theta) / sin)
    out = np.zeros((len(t_query), 4, 4))
    out[:, :3, :3] = mat_from_quat(w0[:, None] * q0 + w1[:, None] * q1)
    out[:, :3, 3] = (1 - a)[:, None] * T[idx, :3, 3] + a[:, None] * T[idx + 1, :3, 3]
    out[:, 3, 3] = 1
    return out
