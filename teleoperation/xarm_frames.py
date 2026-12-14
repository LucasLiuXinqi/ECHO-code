"""Frames and the glove-to-xArm mapping for SLAM teleoperation (pure math; see teleoperation/README.md).

Frames (all right-handed):
  W  SLAM world: ORB-SLAM3's map frame once its IMU is initialised. Gravity is (0, 0, -g): z points up. Its
     heading (x, y) is arbitrary, fixed by the camera's heading when the map started.
  C  glove camera: the left camera of the ECHO module, OpenCV optical axes (x right, y down, z forward). SLAM
     reports T_WC.
  O  operator frame, fixed once per session by the calibration push: z up (= W's z), x the horizontal direction in
     which the operator pushed the glove toward the robot's forward axis, y = z x x (to the operator's left).
  B  xArm base: the arm's own axes (x away from the base, z up); the TCP pose is (x, y, z mm; roll, pitch, yaw rad)
     with R = Rz(yaw) Ry(pitch) Rx(roll).
Two ways to fix O (`xarm_slam_teleop.py --frame`):
  glove (default since 2026-10-24): O is the glove's IMU frame I at the engage moment, tilt included; R_BO = M, a
     fixed signed permutation from the glove's IMU axes to the robot's, measured once per mounting (`glove_mapping`).
  push: O is levelled and its forward set by a push each session, as below.
For the push frame, the operator stands facing the robot's forward axis (`base_from_operator`: +y by the user's
choice of 2026-10-23, +x before) and pushes along it; R_BO puts O's forward on that axis and O's up on B's z, so with forward +y the
operator's left is the base's -x. With R_BW = R_BO R_OW, while engaged, a glove displacement dp_W since the engage
moment moves the TCP by s * R_BW dp_W, and a glove rotation dR_W (about W's axes) turns the TCP by R_BW dR_W R_WB about
B's axes; disengaging freezes the robot and re-engaging re-anchors both.
"""
import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def rpy_to_matrix(rpy):
    """xArm convention R = Rz(yaw) Ry(pitch) Rx(roll), angles in rad."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(R):
    """Inverse of rpy_to_matrix (pitch in [-pi/2, pi/2])."""
    sp = -float(R[2, 0])
    p = math.asin(max(-1.0, min(1.0, sp)))
    if abs(sp) < 1.0 - 1e-9:
        return np.array([math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])])
    return np.array([0.0, p, math.atan2(-R[0, 1], R[1, 1])])       # gimbal lock: roll folded into yaw


def quat_to_matrix(q):
    """(qx, qy, qz, qw) to a rotation matrix."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def rotvec(R):
    """Axis-angle vector of a rotation matrix."""
    th = rotation_angle(R)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:                                        # near pi: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        axis = M[:, int(np.argmax(np.diag(M)))]
        return axis / np.linalg.norm(axis) * th
    return th / (2.0 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rotvec_to_matrix(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def operator_frame(heading_W):
    """R_WO (columns: O's axes in W) from a horizontal heading in W (its vertical part is dropped)."""
    h = np.asarray(heading_W, dtype=float).copy()
    h[2] = 0.0
    n = np.linalg.norm(h)
    if n < 1e-9:
        raise ValueError("heading has no horizontal component")
    x = h / n
    return np.column_stack([x, np.cross(UP, x), UP])


FORWARD_AXES = {"+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0), "+y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0)}


def base_from_operator(forward="+y"):
    """R_BO (columns: O's axes in B) for an operator facing the base axis `forward` (+x, -x, +y or -y)."""
    f = np.array(FORWARD_AXES[forward])
    return np.column_stack([f, np.cross(UP, f), UP])


def hand_directions_rotation(start_rpy, forward="+y"):
    """R (3x3, base frame) that turns the level forward-facing hand into the hand's actual start pose: with the
    teleop's directions rotated by it, the glove's forward, up and left drive the hand's own forward, up and left as it
    sits at the start (a start angled 47 deg from forward). The level hand facing `forward` has the
    flange's x down, y left, z along `forward` (the forward mounting's start, rpy (-90, 90, 0) deg for +y)."""
    f = np.array(FORWARD_AXES[forward])
    down = np.array([0.0, 0.0, -1.0])
    R_level = np.column_stack([down, np.cross(f, down), f])
    return rpy_to_matrix(start_rpy) @ R_level.T


def snap_axis(v, exclude=()):
    """Nearest signed coordinate axis to the direction v: (axis index 0..2, sign +-1, angle to it in degrees)."""
    v = np.asarray(v, dtype=float) / np.linalg.norm(v)
    k = max((i for i in range(3) if i not in exclude), key=lambda i: abs(v[i]))
    return k, (1 if v[k] >= 0 else -1), math.degrees(math.acos(min(1.0, abs(float(v[k])))))


def axis_name(k, sign):
    return f"{'+' if sign > 0 else '-'}{'xyz'[k]}"


def glove_mapping(up_I, forward_I, forward="+y"):
    """M (3x3: robot vector = M @ glove IMU vector) from two directions measured in the glove's IMU axes: the glove's
    up (against gravity, glove held level) and its forward (a push along where the fingers point). Each is snapped to
    the nearest signed IMU axis (forward among the two that are not up). Glove forward drives the robot's `forward`
    axis, glove up its z, and glove left = up x forward the robot's z x forward. Returns (M, report with the snapped axes and how far the measurements were from them)."""
    up_I = np.asarray(up_I, dtype=float) / np.linalg.norm(up_I)
    f = np.asarray(forward_I, dtype=float)
    f = f - (f @ up_I) * up_I                                # the push's part perpendicular to up
    ku, su, up_off = snap_axis(up_I)
    kf, sf, fwd_off = snap_axis(f, exclude=(ku,))
    u_I, f_I = su * np.eye(3)[ku], sf * np.eye(3)[kf]
    f_B = np.array(FORWARD_AXES[forward])
    M = np.outer(f_B, f_I) + np.outer(UP, u_I) + np.outer(np.cross(UP, f_B), np.cross(u_I, f_I))
    report = dict(up_axis=axis_name(ku, su), forward_axis=axis_name(kf, sf), up_off_deg=round(up_off, 1),
                  forward_off_deg=round(fwd_off, 1), robot_forward=forward)
    return M, report


def push_heading(positions_W, min_horizontal_m=0.12, max_rise_ratio=0.5, max_wobble_ratio=0.25):
    """Heading of a calibration push from the glove positions recorded during it (N x 3, in W, in order).

    Returns (heading unit vector in W, report). The push must be mostly horizontal and straight: it fails if the
    horizontal travel is under `min_horizontal_m`, if it rose or fell more than `max_rise_ratio` of that travel, or if
    the path strayed sideways from the straight line by more than `max_wobble_ratio` of it."""
    P = np.asarray(positions_W, dtype=float)
    if len(P) < 5:
        raise ValueError("too few glove positions in the push")
    d = P[-1] - P[0]
    dh = np.array([d[0], d[1], 0.0])
    horizontal = float(np.linalg.norm(dh))
    report = dict(horizontal_m=round(horizontal, 4), rise_m=round(float(d[2]), 4))
    if horizontal < min_horizontal_m:
        raise ValueError(f"push too short: {horizontal * 100:.1f} cm horizontal (need {min_horizontal_m * 100:.0f} cm)")
    if abs(d[2]) > max_rise_ratio * horizontal:
        raise ValueError(f"push not horizontal: rose {d[2] * 100:+.1f} cm over {horizontal * 100:.1f} cm")
    u = d / np.linalg.norm(d)
    rel = P - P[0]
    wobble = float(np.max(np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)))
    report["wobble_m"] = round(wobble, 4)
    if wobble > max_wobble_ratio * float(np.linalg.norm(d)):
        raise ValueError(f"push not straight: strayed {wobble * 100:.1f} cm from the line")
    return dh / horizontal, report


class ClutchMapping:
    """Relative glove-to-TCP mapping anchored at the engage moment.

    `R_WO` is the operator frame, `R_BO` where the operator's axes lie on the base (`base_from_operator`; identity:
    forward = base +x); `scale` multiplies the glove translation, `rot_scale` the glove rotation angle (0 keeps the
    tool orientation fixed). `engage(T_WC, tcp)` anchors the glove pose (4x4) and the TCP pose
    (x, y, z mm, roll, pitch, yaw rad); `target(T_WC)` returns the TCP pose for the current glove pose."""

    def __init__(self, R_WO, scale=1.0, rot_scale=1.0, R_BO=None):
        self.R_WO = np.asarray(R_WO, dtype=float)
        self.R_BO = np.eye(3) if R_BO is None else np.asarray(R_BO, dtype=float)
        self.R_BW = self.R_BO @ self.R_WO.T
        self.scale, self.rot_scale = float(scale), float(rot_scale)
        self.anchor = None

    def engage(self, T_WC, tcp, R_WO=None):
        """Anchor the glove pose and the TCP; R_WO, if given, replaces the operator frame (the glove frame mode passes
        the glove's IMU orientation at this moment; a re-anchor passes nothing and keeps the frame)."""
        if R_WO is not None:
            self.R_WO = np.asarray(R_WO, dtype=float)
            self.R_BW = self.R_BO @ self.R_WO.T
        tcp = np.asarray(tcp, dtype=float)
        self.anchor = dict(p_W=np.asarray(T_WC)[:3, 3].copy(), R_WC=np.asarray(T_WC)[:3, :3].copy(),
                           p_B=tcp[:3].copy(), R_BT=rpy_to_matrix(tcp[3:6]))

    def disengage(self):
        self.anchor = None

    @property
    def engaged(self):
        return self.anchor is not None

    def target(self, T_WC):
        if self.anchor is None:
            raise RuntimeError("not engaged")
        a = self.anchor
        T_WC = np.asarray(T_WC, dtype=float)
        dp_B = self.R_BW @ (T_WC[:3, 3] - a["p_W"])                 # glove travel since engage, on the base axes
        p_B = a["p_B"] + 1000.0 * self.scale * dp_B                # m -> mm
        dR_B = self.R_BW @ (T_WC[:3, :3] @ a["R_WC"].T) @ self.R_BW.T  # glove rotation since engage, base axes
        if self.rot_scale != 1.0:
            dR_B = rotvec_to_matrix(self.rot_scale * rotvec(dR_B))
        R_BT = dR_B @ a["R_BT"]
        return np.concatenate([p_B, matrix_to_rpy(R_BT)])


def clamp_to_box(p_mm, lo_mm, hi_mm):
    """Clamp a TCP position into the workspace box; returns (clamped, was_clamped)."""
    q = np.minimum(np.maximum(np.asarray(p_mm, dtype=float), lo_mm), hi_mm)
    return q, bool(np.any(q != np.asarray(p_mm, dtype=float)))


def limit_step(prev, target, max_mm, max_rad):
    """Move from `prev` toward `target` (TCP poses) by at most max_mm in position and max_rad in orientation."""
    prev, target = np.asarray(prev, dtype=float), np.asarray(target, dtype=float)
    dp = target[:3] - prev[:3]
    n = float(np.linalg.norm(dp))
    p = prev[:3] + (dp * (max_mm / n) if n > max_mm else dp)
    R0, R1 = rpy_to_matrix(prev[3:6]), rpy_to_matrix(target[3:6])
    v = rotvec(R1 @ R0.T)
    th = float(np.linalg.norm(v))
    R = (rotvec_to_matrix(v * (max_rad / th)) if th > max_rad else R1 @ R0.T) @ R0
    return np.concatenate([p, matrix_to_rpy(R)]), (n > max_mm or th > max_rad)
