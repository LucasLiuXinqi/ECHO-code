"""Policy runner core: the robot-side path from a policy chunk or a replayed demo to xArm targets.
Code checks on drawn poses and images, no robot."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learning.poses import mat_from_quat, pose9_from_mat, rotation_angle_deg  # noqa: E402
from learning.representation import Representation  # noqa: E402
from learning.runner_core import (  # noqa: E402
    Plan, PoseHistory, ReadbackTravel, chunk_plan, fisheye_from_tcp, observation_images, policy_state, replay_plan,
    split_views, stored_state, tcp_from_fisheye, tcp_matrix, xarm_pose,
)


def poses(n, seed=0, step=0.01):
    rng = np.random.default_rng(seed)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, 3] = np.cumsum(rng.normal(0, step, (n, 3)), axis=0)
    T[:, :3, :3] = mat_from_quat(np.c_[np.ones(n) * 8, np.cumsum(rng.normal(0, .05, (n, 3)), axis=0)])
    return T


def close(A, B, mm=1e-3, deg=1e-3):
    A, B = np.asarray(A), np.asarray(B)
    return (np.abs(A[..., :3, 3] - B[..., :3, 3]).max() * 1e3 < mm
            and rotation_angle_deg(np.swapaxes(A[..., :3, :3], -1, -2) @ B[..., :3, :3]).max() < deg)


def test_xarm_pose_round_trip_and_tcp_fisheye_inverse():
    pose = np.array([321.5, 40.6, 127.2, -1.5779, -0.1327, 0.0289])
    assert np.allclose(xarm_pose(tcp_matrix(pose)), pose, atol=1e-9)
    T_tf = poses(2, seed=3)[1]
    T_tf[:3, 3] = [.02, -.05, .09]
    assert np.allclose(tcp_from_fisheye(fisheye_from_tcp(pose, T_tf), T_tf), pose, atol=1e-9)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_dataset_chunk_comes_back_as_the_demo_motion_from_wherever_the_robot_stands(seed):
    """Stored episode -> policy view (training) -> chunk_plan (runner) gives the episode's poses, moved rigidly to the
    robot's frame: the relative-action path is consistent end to end."""
    rep = Representation(fps=25, stride=2, obs_indices=[0], action_indices=list(range(20)))
    n = 80
    T = poses(n, seed)
    hand = np.random.default_rng(seed).uniform(0, 1, (n, 5))
    stored = np.concatenate([hand, pose9_from_mat(T)], axis=1)
    k = 10                                              # the observation frame
    states = stored[[k + o for o in rep.state_offsets]]
    actions = stored[[k + o for o in rep.action_offsets]]
    p_state, p_actions = rep.to_policy(states, actions)
    assert np.allclose(p_state[0], policy_state(hand[k], T[k], T[k - rep.stride]))
    G = poses(2, seed + 5, step=.3)[1]                  # where the robot's base frame sees the start
    T_robot = G @ T
    plan = chunk_plan(rep, 1_000_000_000, stored_state(hand[k], T_robot[k]), p_actions)
    want = T_robot[[k + o for o in rep.action_offsets]]
    assert close(plan.T[1:], want) and close(plan.T[0], T_robot[k])
    assert np.allclose(plan.hand[1:], hand[[k + o for o in rep.action_offsets]])
    assert plan.t[1] - plan.t[0] == 80_000_000 and plan.t[-1] - plan.t[0] == 20 * 80_000_000


def test_replay_anchors_the_first_pose_at_the_robot_and_slows_time():
    T = poses(30, 2)
    steps = dict(t_host_ns=5_000_000_000 + np.arange(30) * 40_000_000, valid=np.ones(30, bool),
                 action=np.concatenate([np.full((30, 5), .3), pose9_from_mat(T)], axis=1))
    T_now = poses(2, 7, step=.2)[1]
    plan = replay_plan(steps, T_now, t_start_ns=10**12, time_scale=.5)
    assert close(plan.T[0], T_now)
    rel_demo = np.linalg.inv(T[0]) @ T[-1]
    rel_plan = np.linalg.inv(plan.T[0]) @ plan.T[-1]
    assert close(rel_plan, rel_demo)
    assert plan.t[1] - plan.t[0] == 80_000_000          # half speed
    steps["valid"][3] = False
    with pytest.raises(ValueError, match="invalid steps"):
        replay_plan(steps, T_now, 0)
    with pytest.raises(ValueError, match="never runs faster"):
        replay_plan(dict(steps, valid=np.ones(30, bool)), T_now, 0, time_scale=2)


def test_plan_interpolates_and_holds_its_ends():
    T = poses(3, 4)
    plan = Plan([0, 100, 200], T, np.array([[0.] * 5, [1.] * 5, [1.] * 5]), "test")
    T_mid, h_mid = plan.at(50)
    assert np.allclose(h_mid, .5) and np.allclose(T_mid[:3, 3], (T[0, :3, 3] + T[1, :3, 3]) / 2)
    assert close(plan.at(-10)[0], T[0]) and close(plan.at(500)[0], T[2])
    assert plan.remaining_s(150) == pytest.approx(50e-9)
    with pytest.raises(ValueError):
        Plan([0, 0], T[:2], np.zeros((2, 5)), "bad")


def test_pose_history_reaches_back_one_stride():
    h = PoseHistory(seconds=1.0)
    T = poses(40, 5)
    for i in range(40):
        h.add(i * 40_000_000, T[i])
    assert h.at(0) is None                             # dropped: older than the history span
    assert close(h.at(30 * 40_000_000), T[30])
    mid = h.at(30 * 40_000_000 + 20_000_000)
    assert np.allclose(mid[:3, 3], (T[30, :3, 3] + T[31, :3, 3]) / 2)


def test_split_views_halves_the_packed_frame_at_glove_resolution():
    packed = np.zeros((800, 2560, 3), np.uint8)
    packed[:, :1280] = (0, 0, 200)
    packed[:, 1280:] = (200, 0, 0)
    ok, jpeg = cv2.imencode(".jpg", packed)
    views = split_views(jpeg.tobytes())
    assert views["view0"].shape == (400, 640, 3) and views["view1"].shape == (400, 640, 3)
    assert views["view0"][200, 320, 2] > 150 and views["view1"][200, 320, 0] > 150
    assert split_views(b"not a jpeg") is None


def test_observation_crops_and_returns_rgb():
    img = np.full((400, 640, 3), (10, 200, 30), np.uint8)
    out = observation_images({"view0": img}, {"view0": None}, 224)["view0"]
    assert out.shape == (224, 224, 3) and tuple(out[112, 112]) == (30, 200, 10)       # BGR in, RGB out


def test_readback_travel_inverts_the_lookup_curve_and_the_endpoints():
    ps = np.array([0, .3, 1.])
    qs = np.array([0, .5, 1.])
    rb = ReadbackTravel({j: (1000, 3000) for j in ("thumb", "index_main", "index_tip", "ring_main", "ring_tip")},
                        {"index_main": {"closing": (ps, qs)}})
    assert rb.travel("thumb", 2000) == pytest.approx(.5)
    assert rb.travel("index_main", 1000 + .3 * 2000, "closing") == pytest.approx(.5)
    assert rb.travel("index_main", 1000 + .3 * 2000, "opening") == pytest.approx(.3)    # no such curve: motor fraction
    with pytest.raises(ValueError):
        ReadbackTravel({"thumb": (5, 5)})
