"""The policy runner's pure parts: numpy and OpenCV, no robot, no torch.

The robot side must hand the policy exactly what training saw, and turn its output back into robot targets:

- `split_views`: the robot fisheye's packed MJPEG frame into 640 x 400 views, decoded the way glove_view.py extract
  decodes the glove's (reduced by 2, split in halves).
- `observation_images`: the camera's crop and the resize; RGB, as the exporter stores.
- `tcp_matrix` / `xarm_pose`: the xArm's TCP pose (mm, roll-pitch-yaw rad) and a 4x4 in metres, both ways.
- `stored_state` / `policy_state`: the representation's stored and policy-view state for one observation step.
- `Plan`: timed fisheye poses and hand targets; `chunk_plan` makes one from a policy chunk, `replay_plan` from an aligned
  episode's labels anchored at the robot's current pose (part 25 step 5: the labels on the arm, no policy).
- `ReadbackTravel`: servo positions to glove travel, through the inverse of the teleop's direction lookups, so the
  state is in the glove's unit.
- `PoseHistory`: recent measured fisheye poses, for the pose one stride before the observation.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from learning.episode import crop_resize
from learning.poses import interpolate_poses, invert, mat_from_pose9, pose9_from_mat, relative
from learning.representation import Representation

VIEW_W, VIEW_H = 640, 400
JOINTS = ("thumb", "index_main", "index_tip", "ring_main", "ring_tip")


# --------------------------------------------------------------------------- images

def split_views(jpeg: bytes) -> dict[str, np.ndarray] | None:
    """{view0, view1}: BGR 640 x 400 halves of a packed fisheye frame, or None if it does not decode."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        return None
    mid = img.shape[1] // 2
    out = {}
    for view, half in (("view0", img[:, :mid]), ("view1", img[:, mid:])):
        if half.shape[:2] != (VIEW_H, VIEW_W):
            half = cv2.resize(half, (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
        out[view] = half
    return out


def observation_images(views: dict[str, np.ndarray], crops: dict, size: int,
                       names=("view0",)) -> dict[str, np.ndarray]:
    """{view: RGB size x size uint8}: cropped and resized, as in training."""
    import cv2
    return {v: cv2.cvtColor(crop_resize(views[v], crops.get(v), size), cv2.COLOR_BGR2RGB) for v in names}


# --------------------------------------------------------------------------- frames

def rpy_matrix(rpy) -> np.ndarray:
    """xArm convention R = Rz(yaw) Ry(pitch) Rx(roll) (as teleoperation/xarm_frames.py)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(R: np.ndarray) -> np.ndarray:
    sp = -float(R[2, 0])
    p = math.asin(max(-1.0, min(1.0, sp)))
    if abs(sp) < 1.0 - 1e-9:
        return np.array([math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])])
    return np.array([0.0, p, math.atan2(-R[0, 1], R[1, 1])])


def tcp_matrix(pose_mm_rad) -> np.ndarray:
    """xArm TCP pose [x, y, z mm, roll, pitch, yaw rad] -> 4x4 in metres."""
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(pose_mm_rad[3:6])
    T[:3, 3] = np.asarray(pose_mm_rad[:3], float) / 1000
    return T


def xarm_pose(T: np.ndarray) -> np.ndarray:
    """4x4 in metres -> xArm TCP pose [x, y, z mm, roll, pitch, yaw rad]."""
    return np.concatenate([np.asarray(T[:3, 3]) * 1000, matrix_rpy(T[:3, :3])])


def fisheye_from_tcp(pose_mm_rad, T_tcp_fisheye: np.ndarray) -> np.ndarray:
    return tcp_matrix(pose_mm_rad) @ T_tcp_fisheye


def tcp_from_fisheye(T_base_fisheye: np.ndarray, T_tcp_fisheye: np.ndarray) -> np.ndarray:
    """xArm TCP target that puts the fisheye at T_base_fisheye."""
    return xarm_pose(T_base_fisheye @ invert(T_tcp_fisheye))


# --------------------------------------------------------------------------- state

def stored_state(q: np.ndarray, T: np.ndarray) -> np.ndarray:
    """[hand joints (5), fisheye pose (9)] as the dataset stores it (here in the robot base frame)."""
    return np.concatenate([np.asarray(q, float), pose9_from_mat(T)])


def policy_state(q: np.ndarray, T_now: np.ndarray, T_prev: np.ndarray) -> np.ndarray:
    """The policy's state for one observation step: hand joints and the pose one stride ago, in the current frame
    (Representation.to_policy with obs_indices [0])."""
    return np.concatenate([np.asarray(q, float), pose9_from_mat(relative(T_now, T_prev))])


class PoseHistory:
    """Measured fisheye poses (host ns, 4x4) over the last few seconds."""

    def __init__(self, seconds: float = 3.0):
        self.items: deque = deque()
        self.span_ns = int(seconds * 1e9)

    def add(self, t_ns: int, T: np.ndarray) -> None:
        if self.items and t_ns <= self.items[-1][0]:
            return
        self.items.append((int(t_ns), np.asarray(T, float)))
        while self.items and self.items[-1][0] - self.items[0][0] > self.span_ns:
            self.items.popleft()

    def at(self, t_ns: int) -> np.ndarray | None:
        """The pose at t_ns (interpolated); None if the history does not reach back that far."""
        if len(self.items) < 2 or t_ns < self.items[0][0]:
            return None
        t = np.array([i[0] for i in self.items], float)
        T = np.stack([i[1] for i in self.items])
        return interpolate_poses(np.array([float(t_ns)]), t, T)[0]


# --------------------------------------------------------------------------- plans

class Plan:
    """Fisheye poses (N, 4, 4) and hand targets (N, 5) at host times (N,) ns; between them position is linear, rotation
    slerped and the hand linear; before the first and after the last time the ends hold."""

    def __init__(self, t_ns, T, hand, source: str):
        self.t = np.asarray(t_ns, np.int64)
        self.T = np.asarray(T, float)
        self.hand = np.asarray(hand, float)
        self.source = source
        if len(self.t) < 1 or len(self.t) != len(self.T) or len(self.t) != len(self.hand):
            raise ValueError("a plan needs matching, non-empty times, poses and hand targets")
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("plan times must increase")

    @property
    def end_ns(self) -> int:
        return int(self.t[-1])

    def remaining_s(self, now_ns: int) -> float:
        return (self.end_ns - now_ns) / 1e9

    def at(self, t_ns: int) -> tuple[np.ndarray, np.ndarray]:
        if len(self.t) == 1 or t_ns <= self.t[0]:
            return self.T[0].copy(), self.hand[0].copy()
        if t_ns >= self.t[-1]:
            return self.T[-1].copy(), self.hand[-1].copy()
        T = interpolate_poses(np.array([float(t_ns)]), self.t.astype(float), self.T)[0]
        hand = np.array([np.interp(float(t_ns), self.t.astype(float), self.hand[:, k]) for k in range(self.hand.shape[1])])
        return T, hand


def chunk_plan(rep: Representation, t_obs_ns: int, state: np.ndarray, policy_actions: np.ndarray) -> Plan:
    """A policy chunk (H, 14), policy view, to a Plan in the frame `state`'s pose lives in (the base frame). Action i is
    for t_obs + (action_indices[i] + 1) * stride frames; the plan starts at the observed pose, so the first segment
    leaves from where the arm was when the frame was taken."""
    absolute = rep.to_absolute(state, policy_actions)
    times = [int(t_obs_ns + (i + 1) * rep.stride * 1e9 / rep.fps) for i in rep.action_indices[:len(absolute)]]
    T = np.concatenate([mat_from_pose9(state[5:14])[None], mat_from_pose9(absolute[:, 5:14])])
    hand = np.concatenate([absolute[:1, :5], absolute[:, :5]])
    return Plan([int(t_obs_ns)] + times, T, hand, "policy")


class StepClock:
    """A replay played in steps. The plan is read at
    a cursor (plan time from 0 to end_ns) that only advances while a step plays; a step is step_ns of plan time.
    enter(): while a step plays it pauses (the arm holds); while paused mid-step it resumes to that step's end; at a
    step's end it starts the next step; at the end it reports "finished". advance(dt_ns) moves the cursor and returns
    "step done" (or "end") when it reaches the step's end in that call."""

    def __init__(self, end_ns: int, step_ns: int):
        if step_ns <= 0 or end_ns < 0:
            raise ValueError("need step_ns > 0 and end_ns >= 0")
        self.end_ns, self.step_ns = int(end_ns), int(step_ns)
        self.cursor = self.seg_end = 0
        self.playing = False

    @property
    def steps(self) -> int:
        return max(1, -(-self.end_ns // self.step_ns))

    @property
    def step(self) -> int:
        """1-based number of the step being played (or last played)."""
        return max(1, -(-self.seg_end // self.step_ns))

    @property
    def finished(self) -> bool:
        return self.cursor >= self.end_ns and not self.playing

    def enter(self) -> str:
        if self.playing:
            self.playing = False
            return "paused"
        if self.cursor >= self.end_ns:
            return "finished"
        if self.cursor < self.seg_end:
            self.playing = True
            return "resumed"
        self.seg_end = min(self.cursor + self.step_ns, self.end_ns)
        self.playing = True
        return "step"

    def advance(self, dt_ns: int) -> str | None:
        if not self.playing:
            return None
        self.cursor = min(self.cursor + max(0, int(dt_ns)), self.seg_end)
        if self.cursor >= self.seg_end:
            self.playing = False
            return "end" if self.cursor >= self.end_ns else "step done"
        return None


def replay_plan(steps: dict, T_base_fisheye_now: np.ndarray, t_start_ns: int, time_scale: float = 1.0) -> Plan:
    """An aligned episode's labels as a Plan: each pose's motion relative to the episode's first pose is applied from
    the robot's current fisheye pose (relative actions, as the policy's), and time runs at time_scale (0.5 = half
    speed). The hand follows the episode's hand targets."""
    if not 0 < time_scale <= 1.0:
        raise ValueError("time_scale must be in (0, 1]: a replay never runs faster than the demo")
    valid = np.asarray(steps["valid"], bool)
    if not valid.all():
        raise ValueError(f"the episode has {int((~valid).sum())} invalid steps; replay needs a complete one")
    t = np.asarray(steps["t_host_ns"], np.int64)
    T_ep = mat_from_pose9(np.asarray(steps["action"], float)[:, 5:14])
    anchor = np.asarray(T_base_fisheye_now, float) @ invert(T_ep[0])
    times = t_start_ns + np.round((t - t[0]) / time_scale).astype(np.int64)
    return Plan(times, anchor[None] @ T_ep, np.asarray(steps["action"], float)[:, :5], "replay")


# --------------------------------------------------------------------------- hand readback

class ReadbackTravel:
    """Servo position (counts) -> glove travel. Tips and thumb: the motor fraction between the calibrated endpoints.
    Main joints with a teleop lookup: the inverse of the curve in use (opening or closing), as
    data_collection/teleop_view_process.py converts the teleop's robot readback."""

    def __init__(self, endpoints: dict[str, tuple[int, int]], curves: dict[str, dict[str, tuple]] | None = None):
        self.endpoints = {j: (int(o), int(c)) for j, (o, c) in endpoints.items()}
        self.curves = curves or {}
        for j, (o, c) in self.endpoints.items():
            if o == c:
                raise ValueError(f"{j}: open and closed endpoints are equal")

    def travel(self, joint: str, counts: float, curve: str | None = None) -> float:
        o, c = self.endpoints[joint]
        p = (float(counts) - o) / (c - o)
        if joint in self.curves and curve in self.curves[joint] and 0 <= p <= 1:
            ps, qs = self.curves[joint][curve]
            return float(np.interp(p, ps, qs))
        return p

    def vector(self, counts: dict[str, float], curves: dict[str, str] | None = None) -> np.ndarray:
        curves = curves or {}
        return np.array([self.travel(j, counts[j], curves.get(j)) for j in JOINTS])
