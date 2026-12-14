"""Teleop --arm start pose (xarm_slam_teleop.XArm.go_to_start) against a fake controller: a code check, no arm."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleoperation"))
import xarm_slam_teleop as teleop  # noqa: E402

INITIAL = [6.8, 10.0, 0.2, 22.1, 0.1, 13.9, 7.2]                  # the controller's initial position, 2026-10-23


class FakeController:
    def __init__(self, joints):
        self.joints, self.moves, self.error_code, self.mode, self.state = list(joints), [], 0, 0, 4

    def get_initial_point(self):
        return 0, list(INITIAL)

    def get_servo_angle(self, is_radian=False):
        return 0, list(self.joints)

    def set_servo_angle(self, angle, speed, mvacc, wait, is_radian):
        assert not is_radian and speed <= 20 and wait
        self.moves.append(list(angle)); self.joints = list(angle)
        return 0

    def motion_enable(self, enable):
        pass

    def set_mode(self, mode):
        self.mode = mode

    def set_state(self, state):
        self.state = state


def arm_with(joints):
    arm = teleop.XArm.__new__(teleop.XArm)
    arm.arm = FakeController(joints)
    return arm


def test_rotates_j7_after_confirmation_when_the_arm_is_at_the_initial_position():
    arm, asked = arm_with(INITIAL), []
    arm.go_to_start(-90.0, asked.append)
    assert len(asked) == 1 and "j7 7.2 -> -82.8" in asked[0]
    assert arm.arm.moves == [INITIAL[:6] + [-82.8]]


def test_no_move_when_already_at_the_start_pose():
    arm, asked = arm_with(INITIAL[:6] + [-82.6]), []
    arm.go_to_start(-90.0, asked.append)
    assert asked == [] and arm.arm.moves == []


def test_refuses_when_other_joints_are_far_from_the_initial_position():
    arm = arm_with([6.8, 25.0, 0.2, 22.1, 0.1, 13.9, 7.2])          # j2 15 deg off
    with pytest.raises(SystemExit, match="not near its initial position"):
        arm.go_to_start(-90.0, lambda text: None)
    assert arm.arm.moves == []


def test_quit_at_the_prompt_does_not_move():
    arm = arm_with(INITIAL)

    def quit_(text):
        raise SystemExit("quit before moving")
    with pytest.raises(SystemExit):
        arm.go_to_start(-90.0, quit_)
    assert arm.arm.moves == []


class FakeWithKinematics(FakeController):
    """Flange height as a made-up function of j2 (code check only): z = 125 - 4 * (j2 - 10) mm."""
    def get_forward_kinematics(self, q, input_is_radian=False, return_is_radian=False):
        return 0, [300.0, 40.0, 125.0 - 4.0 * (q[1] - 10.0), 180.0, 0.0, 90.0]


def test_return_to_start_moves_back_when_the_path_stays_above_the_floor():
    ctl = FakeWithKinematics([12.0, 25.0, 3.0, 30.0, 5.0, 20.0, -60.0])     # j2 15 deg off: flange 60 mm lower
    result = teleop.return_to_start(ctl, -90.0, floor_z=50.0)
    assert result.startswith("at the start pose") and ctl.moves == [INITIAL[:6] + [-82.8]]


def test_return_to_start_refuses_below_the_floor_far_away_or_with_an_error():
    low = FakeWithKinematics([6.8, 30.0, 0.2, 22.1, 0.1, 13.9, -82.8])     # flange at 45 mm, under the 50 mm floor
    assert "below the floor" in teleop.return_to_start(low, -90.0, floor_z=50.0) and low.moves == []
    far = FakeWithKinematics([60.0, 10.0, 0.2, 22.1, 0.1, 13.9, -82.8])     # j1 53 deg away
    assert "move it by hand" in teleop.return_to_start(far, -90.0, floor_z=50.0) and far.moves == []
    err = FakeWithKinematics(INITIAL); err.error_code = 31
    assert "controller error 31" in teleop.return_to_start(err, -90.0, floor_z=50.0) and err.moves == []
    there = FakeWithKinematics(INITIAL[:6] + [-82.8])
    assert teleop.return_to_start(there, -90.0, floor_z=50.0) == "already at the start pose" and there.moves == []


def test_home_check_plans_without_moving():
    ctl = FakeWithKinematics([12.0, 25.0, 3.0, 30.0, 5.0, 20.0, -60.0])
    result = teleop.return_to_start(ctl, -90.0, floor_z=50.0, move=False)
    assert result.startswith("would return: j1 12.0 -> 6.8") and "lowest point on the way z 65" in result and ctl.moves == []
