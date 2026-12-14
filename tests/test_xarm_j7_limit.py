"""The j7 hard limit of the xArm teleop (xarm_slam_teleop.py): code checks against a made-up inverse kinematics.

The fake IK follows what the real arm's controller gave on 2026-10-26 at the start height: j7 moves about -0.84 deg
per degree of tool yaw, and a little with x. It says nothing about the real arm beyond that slope.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleoperation"))
sys.path.insert(0, str(ROOT / "tests"))
import xarm_slam_teleop as teleop  # noqa: E402
from test_xarm_teleop_start import FakeController, INITIAL, arm_with  # noqa: E402

YAW0 = math.radians(90.0)                       # tool yaw at the start pose, where j7 is -82.8


def fake_ik(pose):
    j7 = -82.8 - 0.84 * math.degrees(pose[5] - YAW0) - 0.02 * (pose[0] - 320.0)
    return [6.8, 10.0, 0.2, 22.1, 0.1, 13.9, j7]


def pose(yaw_deg, x=320.0):
    return np.array([x, 41.0, 125.0, math.pi, 0.0, YAW0 + math.radians(yaw_deg)])


def test_targets_inside_the_limit_pass_unchanged():
    step = pose(20.0)                            # j7 -99.6
    out, state, q = teleop.j7_guard(step, pose(19.0), fake_ik)
    assert out is step and state is None and abs(q[6] - (-99.6)) < 0.01


def test_a_turn_past_the_limit_keeps_the_translation_with_the_last_orientation():
    command = pose(30.0)                         # j7 -108.0, inside
    step = pose(33.0, x=330.0)                   # turning further: j7 -110.7 - 0.2
    out, state, q = teleop.j7_guard(step, command, fake_ik)
    assert out is not None and out[0] == 330.0 and np.allclose(out[3:6], command[3:6])
    assert state == "turn held" and q[6] >= teleop.J7_MIN_DEG + teleop.J7_PLAN_MARGIN_DEG
    assert "tool turn held" in teleop.j7_message(state, q)


def test_holds_when_even_the_last_orientation_would_pass_the_limit():
    command = pose(31.8)                         # j7 -109.5: inside the limit, inside the 1 deg margin
    out, state, q = teleop.j7_guard(pose(32.0, x=322.0), command, fake_ik)
    assert out is None and state == "holding"
    assert "holding" in teleop.j7_message(state, q) and f"{q[6]:.1f}" in teleop.j7_message(state, q)


def test_the_margin_and_a_stricter_limit():
    just_inside = pose(30.9)                     # j7 -108.76
    assert teleop.j7_guard(just_inside, just_inside, fake_ik)[0] is not None
    assert teleop.j7_guard(just_inside, pose(0.0), fake_ik, j7_min=-100.0)[0] is not None   # orientation kept
    assert teleop.j7_guard(just_inside, pose(25.0), fake_ik, j7_min=-100.0)[0] is None      # -103.8: held too


def test_no_ik_solution_holds_and_the_other_joints_are_free():
    step = pose(5.0)
    out, state, q = teleop.j7_guard(step, step, lambda p: None)
    assert out is None and state == "no IK" and q is None
    flipped = lambda p: [51.9, 51.1, -58.4, 46.1, -108.2, -44.3, 0.9]        # what the controller gave 30 mm lower
    out, state, _ = teleop.j7_guard(step, step, flipped)                    # far from the arm, j7 fine: passes
    assert out is step and state is None                                    # (only j7 matters)
    assert teleop.j7_guard(step, step, lambda p: flipped(p)[:6] + [-115.0])[1] == "holding"
    assert teleop.j7_guard(step, step, lambda p: flipped(p)[:6] + [178.0])[1] is None          # no upper limit


def test_state_lines_at_most_once_per_period():
    lines = []
    note = teleop.StateNote(1.0, lines.append)
    assert not note.update(None, "released", 0.0)                           # nothing to announce yet
    assert note.update("turn held", "held", 0.1)
    for k in range(30):                                                     # flicker at the limit for 0.9 s
        note.update(None if k % 2 else "turn held", "released" if k % 2 else "held", 0.11 + 0.03 * k)
    assert lines == ["held"]
    assert note.update(None, "released", 1.2)                               # the later state, once the period is over
    assert not note.update(None, "released", 3.0)
    assert lines == ["held", "released"]


def test_measured_j7_stop_threshold():
    assert not teleop.j7_past_limit([0] * 6 + [-109.7])
    assert teleop.j7_past_limit([0] * 6 + [-109.85])
    assert teleop.j7_past_limit([0] * 6 + [-110.1])
    assert not teleop.j7_past_limit(None)


class FakeOnline(FakeController):
    def __init__(self, joints_deg):
        super().__init__(joints_deg)
        self.mode, self.state = 7, 0
        self.angles = [math.radians(v) for v in joints_deg]


def test_check_stops_the_arm_at_the_limit():
    arm = teleop.XArm.__new__(teleop.XArm)
    arm.j7_min = teleop.J7_MIN_DEG
    arm.arm = FakeOnline(INITIAL[:6] + [-100.0])
    assert arm.check() is None
    arm.arm = FakeOnline(INITIAL[:6] + [-110.05])
    assert "hard limit" in arm.check()


def test_start_and_return_refuse_a_j7_target_past_the_limit():
    arm = arm_with(INITIAL)
    with pytest.raises(SystemExit, match="past the j7 limit"):
        arm.go_to_start(-118.0, lambda text: None)                   # 7.2 - 118 = -110.8
    assert arm.arm.moves == []
    result = teleop.return_to_start(FakeController(INITIAL), -118.0, floor_z=100.0)
    assert result.startswith("not returning") and "j7 limit" in result
    arm = arm_with(INITIAL[:6] + [-110.1])                               # parked past the limit (2026-10-26)
    arm.go_to_start(-90.0, lambda text: None)                           # the start move turns j7 back to -82.8
    assert arm.arm.moves == [INITIAL[:6] + [-82.8]]


def test_the_option_can_only_tighten(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["xarm_slam_teleop.py", "--j7-min-deg", "-120"])
    with pytest.raises(SystemExit):
        teleop.main()
    assert "only be stricter" in capsys.readouterr().err
