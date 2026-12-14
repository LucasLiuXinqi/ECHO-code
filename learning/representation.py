"""What the policy sees versus what the dataset stores; numpy only.

Stored per frame, at the fisheye rate, in the episode's frame:
    observation.state = [hand joints (5), TCP pose (9)]       hand: travel fraction 0 open .. 1 closed
    action            = [hand targets (5), TCP pose (9)]       TCP pose: position + 6D rotation

The policy sees, at a stride of `stride` stored frames:
    state  per observation step o: [hand joints at o, TCP pose one stride before o, in the current TCP frame]
    action i (i = the policy's action index): [hand targets at t + (i + 1) stride,
                                               TCP pose at t + (i + 1) stride, in the current TCP frame]
so each chunk is relative to where the TCP is now (UMI's relative trajectory) and means the same
in teleop data (robot base frame) and glove data (a SLAM map frame per episode). `to_absolute`
undoes it at execution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from learning.poses import compose, mat_from_pose9, pose9_from_mat, relative

HAND = slice(0, 5)
POSE = slice(5, 14)
DIM = 14
STATE_NAMES = ["thumb", "index_main", "index_tip", "ring_main", "ring_tip",
               "x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21"]
ACTION_NAMES = [f"{n}_target" for n in STATE_NAMES[:5]] + STATE_NAMES[5:]


@dataclass
class Representation:
    fps: int = 25
    stride: int = 2
    obs_indices: list[int] = field(default_factory=lambda: [0])
    action_indices: list[int] = field(default_factory=lambda: list(range(20)))

    @property
    def state_offsets(self) -> list[int]:
        """Stored-frame offsets of the states needed: each observation step and one stride before it."""
        return sorted({o * self.stride for o in self.obs_indices} | {(o - 1) * self.stride for o in self.obs_indices})

    @property
    def action_offsets(self) -> list[int]:
        return [(i + 1) * self.stride for i in self.action_indices]

    @property
    def image_offsets(self) -> list[int]:
        return [o * self.stride for o in self.obs_indices]

    def delta_timestamps(self, image_keys, *, images_with_time: bool) -> dict[str, list[float]]:
        """LeRobotDataset delta_timestamps. With one observation step and `images_with_time` False,
        images load without a time axis, as ACT expects."""
        d = {"observation.state": [k / self.fps for k in self.state_offsets],
             "action": [k / self.fps for k in self.action_offsets]}
        if images_with_time:
            d.update({key: [k / self.fps for k in self.image_offsets] for key in image_keys})
        return d

    def to_policy(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """states: (len(state_offsets), 14) stored; actions: (len(action_offsets), 14) stored.
        Returns (len(obs_indices), 14) policy states and (len(action_indices), 14) policy actions."""
        states = np.asarray(states, float)
        actions = np.asarray(actions, float)
        offsets = self.state_offsets
        at = {k: states[i] for i, k in enumerate(offsets)}
        current = mat_from_pose9(at[0][POSE])
        out_states = []
        for o in self.obs_indices:
            previous = mat_from_pose9(at[(o - 1) * self.stride][POSE])
            out_states.append(np.concatenate([at[o * self.stride][HAND], pose9_from_mat(relative(current, previous))]))
        rel = pose9_from_mat(relative(current[None], mat_from_pose9(actions[:, POSE])))
        out_actions = np.concatenate([actions[:, HAND], rel], axis=1)
        return np.stack(out_states), out_actions

    def to_absolute(self, current_state: np.ndarray, policy_actions: np.ndarray) -> np.ndarray:
        """Policy actions (H, 14) back to [hand targets, TCP pose in the frame current_state's pose lives in]."""
        current = mat_from_pose9(np.asarray(current_state, float)[POSE])
        poses = pose9_from_mat(compose(current[None], mat_from_pose9(np.asarray(policy_actions, float)[:, POSE])))
        return np.concatenate([np.asarray(policy_actions, float)[:, HAND], poses], axis=1)

    def to_dict(self) -> dict:
        return dict(asdict(self), layout=dict(state=STATE_NAMES, action=ACTION_NAMES),
                    meaning=__doc__.strip().splitlines()[0])

    @classmethod
    def from_dict(cls, d: dict) -> Representation:
        return cls(fps=d["fps"], stride=d["stride"], obs_indices=list(d["obs_indices"]),
                   action_indices=list(d["action_indices"]))
