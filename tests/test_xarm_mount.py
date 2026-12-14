"""The forward mounting's start, return and transfer moves and its site-file commands (xarm_slam_teleop.py) against
fake controllers: code checks, no arm."""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleoperation"))
sys.path.insert(0, str(ROOT / "tests"))
import xarm_frames as xf  # noqa: E402
import xarm_slam_teleop as teleop  # noqa: E402
from test_xarm_teleop_start import INITIAL, FakeController, FakeWithKinematics, arm_with  # noqa: E402

FORWARD = [-22.4, 22.1, 11.9, 34.6, 77.0, 88.4, -82.8]


def test_forward_start_move_turns_only_j7_and_refuses_from_far():
    arm, asked = arm_with(FORWARD[:6] + [0.0]), []
    arm.go_to_joints(FORWARD, asked.append, "FORWARD START POSE", "the forward start pose", "jog it there")
    assert len(asked) == 1 and "j7 0.0 -> -82.8" in asked[0]
    assert arm.arm.moves == [FORWARD]
    arm = arm_with(INITIAL)                                        # at the controller's initial position: far
    with pytest.raises(SystemExit, match="not near the forward start pose.*jog it there"):
        arm.go_to_joints(FORWARD, lambda text: None, "FORWARD START POSE", "the forward start pose", "jog it there")
    assert arm.arm.moves == []


def test_home_returns_to_the_forward_joints_not_the_initial_position():
    near = [v + 10.0 for v in FORWARD[:6]] + [-40.0]
    near[1] = FORWARD[1] - 5.0                                     # fake FK: z = 125 - 4 (j2 - 10), above the floor
    ctl = FakeWithKinematics(near)
    result = teleop.return_to_start(ctl, -90.0, floor_z=50.0, target_joints=FORWARD)
    assert result.startswith("at the start pose") and ctl.moves == [FORWARD]
    ctl = FakeWithKinematics([v + 50.0 for v in FORWARD[:6]] + [-82.8])
    assert "deg from the start pose" in teleop.return_to_start(ctl, -90.0, floor_z=50.0, target_joints=FORWARD)
    assert ctl.moves == []


def test_transfer_from_the_initial_position_keeps_j7_and_checks_the_floor():
    ctl, asked = FakeWithKinematics(INITIAL), []
    reached, result = teleop.to_forward_start(ctl, FORWARD, floor_z=50.0, confirm=asked.append)
    assert reached == FORWARD[:6] + [INITIAL[6]] and ctl.moves == [FORWARD[:6] + [INITIAL[6]]]
    assert "hand OFF the arm" in asked[0] and result.startswith("at the forward start")
    ctl = FakeWithKinematics(INITIAL)                              # fake FK: z = 125 - 4 (j2 - 10) -> 76.6 at the end
    reached, result = teleop.to_forward_start(ctl, FORWARD, floor_z=100.0, confirm=lambda text: None)
    assert reached is None and "below the floor" in result and ctl.moves == []
    ctl = FakeWithKinematics(FORWARD)                              # not at the initial position
    reached, result = teleop.to_forward_start(ctl, FORWARD, floor_z=50.0, confirm=lambda text: None)
    assert reached is None and "this move starts there" in result and ctl.moves == []


def test_transfer_to_a_saved_pose_goes_to_its_j7():
    ctl, asked = FakeWithKinematics(INITIAL), []
    reached, result = teleop.to_forward_start(ctl, FORWARD, floor_z=50.0, confirm=asked.append, keep_j7=False)
    assert reached == FORWARD and ctl.moves == [FORWARD] and f"j7 {INITIAL[6]:.1f} -> {FORWARD[6]:.1f}" in asked[0]


def fake_sdk(monkeypatch, joints, rpy_deg):
    """xarm.wrapper.XArmAPI replaced by a fake reading `joints` and a flange orientation rpy_deg."""
    class API(FakeWithKinematics):
        def __init__(self, ip, is_radian=False):
            super().__init__(joints)
            self.tcp_offset = [0.0] * 6

        def get_position(self, is_radian=False):
            return 0, [321.0, 41.0, 127.0, *rpy_deg]

        def disconnect(self):
            pass
    wrapper = types.ModuleType("xarm.wrapper")
    wrapper.XArmAPI = API
    monkeypatch.setitem(sys.modules, "xarm", types.ModuleType("xarm"))
    monkeypatch.setitem(sys.modules, "xarm.wrapper", wrapper)
    monkeypatch.setattr(teleop.time, "sleep", lambda s: None)
    monkeypatch.setattr(teleop, "other_arm_jobs", lambda: [])


def run_main(monkeypatch, tmp_path, *argv):
    monkeypatch.setattr(sys, "argv", ["xarm_slam_teleop.py", "--log", str(tmp_path), *argv])
    return teleop.main()


def test_set_mount_record_start_and_home(tmp_path, monkeypatch, capsys):
    site = tmp_path / "arm_site.json"
    site.write_text(json.dumps(dict(floor_z_mm=50.0)))
    fake_sdk(monkeypatch, FORWARD, [-90.4, -7.6, 1.7])           # flange facing robot +y
    assert run_main(monkeypatch, tmp_path, "--set-mount", "forward") == 0
    assert "NOT SAVED" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no forward start pose"):
        run_main(monkeypatch, tmp_path, "--home")
    assert run_main(monkeypatch, tmp_path, "--record-start") == 0
    saved = json.loads(site.read_text())
    assert saved["mount"] == "forward" and saved["forward_start_joints"] == FORWARD
    assert run_main(monkeypatch, tmp_path, "--home") == 0           # already there
    assert "already at the start pose" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already mounted forward"):
        run_main(monkeypatch, tmp_path, "--to-forward-start")


def test_record_start_refuses_a_pose_that_does_not_face_forward(tmp_path, monkeypatch):
    (tmp_path / "arm_site.json").write_text(json.dumps(dict(floor_z_mm=50.0, mount="forward")))
    fake_sdk(monkeypatch, INITIAL, [180.0, 0.0, 0.0])               # flange pointing at the table
    with pytest.raises(SystemExit, match="not a forward pose"):
        run_main(monkeypatch, tmp_path, "--record-start")
    assert "forward_start_joints" not in json.loads((tmp_path / "arm_site.json").read_text())


def test_record_floor_per_mounting(tmp_path, monkeypatch):
    site = tmp_path / "arm_site.json"
    site.write_text(json.dumps(dict(floor_z_mm=50.0, mount="forward")))
    fake_sdk(monkeypatch, FORWARD, [-90.4, -7.6, 1.7])
    assert run_main(monkeypatch, tmp_path, "--record-floor") == 0
    saved = json.loads(site.read_text())
    assert saved["floor_z_mm"] == 50.0 and saved["forward_floor_z_mm"] == 127.0


def test_record_fold_saves_the_joints_and_mounting_and_keeps_the_rest(tmp_path, monkeypatch, capsys):
    site = tmp_path / "arm_site.json"
    site.write_text(json.dumps(dict(floor_z_mm=50.0, mount="forward", forward_start_joints=FORWARD)))
    fake_sdk(monkeypatch, INITIAL, [180.0, 0.0, 0.0])
    assert run_main(monkeypatch, tmp_path, "--record-fold") == 0
    saved = json.loads(site.read_text())
    assert saved["fold_joints"] == INITIAL and saved["fold_mount"] == "forward" and len(saved["fold_tcp"]) == 6
    assert saved["forward_start_joints"] == FORWARD and saved["floor_z_mm"] == 50.0
    assert "folding pose recorded (forward mounting)" in capsys.readouterr().out


FOLD = [-19.76, -7.69, -101.39, 1.35, 78.86, 164.97, 89.37]


def test_stepped_move_goes_step_by_step_along_the_joint_line_asking_before_each():
    ctl, asked = FakeWithKinematics(FORWARD), []
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 4, lambda text: asked.append(text) or True, floor_z=-1000.0,
                                 log=lambda text: None)
    assert result.startswith("at the folding pose") and len(ctl.moves) == 4 and len(asked) == 4
    for k, move in enumerate(ctl.moves, 1):
        assert move == pytest.approx([s + (g - s) * k / 4 for s, g in zip(FORWARD, FOLD)])
    assert "step 1/4 (25 %)" in asked[0] and "Enter moves" in asked[0]


def test_stepped_move_holds_on_q_and_refuses_away_from_its_start():
    ctl = FakeWithKinematics(FORWARD)
    answers = iter([True, True, False])
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 10, lambda text: next(answers), floor_z=-1000.0, log=lambda t: None)
    assert result.startswith("stopped after step 2 of 10") and len(ctl.moves) == 2
    ctl = FakeWithKinematics(FORWARD[:2] + [FORWARD[2] + 2.0] + FORWARD[3:])
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 10, lambda text: True, floor_z=-1000.0, log=lambda t: None)
    assert "not at home" in result and "j3 reads 13.9" in result and ctl.moves == []
    ctl = FakeWithKinematics(FORWARD); ctl.error_code = 31
    assert "controller error 31" in teleop.stepped_move(ctl, FORWARD, FOLD, 10, lambda t: True, -1000.0) and not ctl.moves
    ctl = FakeWithKinematics(FORWARD)                               # fake FK: the flange goes below a high floor
    assert "below the floor" in teleop.stepped_move(ctl, FORWARD, FOLD, 10, lambda t: True, 500.0) and not ctl.moves


def test_stepped_move_stops_when_a_step_is_not_reached():
    class Short(FakeWithKinematics):
        def set_servo_angle(self, angle, speed, mvacc, wait, is_radian):
            super().set_servo_angle(angle, speed, mvacc, wait, is_radian)
            self.joints[2] += 1.0                                   # j3 1 deg short
            return 0
    ctl = Short(FORWARD)
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 10, lambda t: True, floor_z=-1000.0, log=lambda t: None)
    assert result.startswith("step 1 failed") and len(ctl.moves) == 1


def test_fold_and_unfold_from_the_site_file(tmp_path, monkeypatch, capsys):
    site = tmp_path / "arm_site.json"
    site.write_text(json.dumps(dict(floor_z_mm=-1000.0, mount="forward", forward_start_joints=FORWARD,
                                    fold_joints=FOLD, fold_mount="forward")))
    fake_sdk(monkeypatch, FORWARD, [-90.4, -7.6, 1.7])
    monkeypatch.setattr(teleop.Keyboard, "poll", lambda self: "")
    assert run_main(monkeypatch, tmp_path, "--fold", "--fold-steps", "5") == 0
    assert "at the folding pose" in capsys.readouterr().out
    fake_sdk(monkeypatch, FOLD, [-90.4, -7.6, 1.7])
    assert run_main(monkeypatch, tmp_path, "--unfold", "--fold-steps", "5") == 0
    assert "at home" in capsys.readouterr().out
    fake_sdk(monkeypatch, FOLD, [-90.4, -7.6, 1.7])                 # --fold from the folding pose: not at home
    assert run_main(monkeypatch, tmp_path, "--fold") == 1             # default: one move
    assert "not at home" in capsys.readouterr().out


def test_one_step_is_one_continuous_move_and_ctrl_c_stops_the_arm():
    ctl, asked = FakeWithKinematics(FORWARD), []
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 1, lambda t: asked.append(t) or True, floor_z=-1000.0,
                                 log=lambda t: None)
    assert result.startswith("at the folding pose") and len(ctl.moves) == 1 and len(asked) == 1
    assert ctl.moves[0] == pytest.approx(FOLD)
    assert asked[0].startswith("to the folding pose [")

    class Interrupted(FakeWithKinematics):
        def set_servo_angle(self, angle, speed, mvacc, wait, is_radian):
            self.joints = [s + (g - s) / 3 for s, g in zip(self.joints, angle)]   # a third of the way
            raise KeyboardInterrupt
    ctl = Interrupted(FORWARD)
    result = teleop.stepped_move(ctl, FORWARD, FOLD, 1, lambda t: True, floor_z=-1000.0, log=lambda t: None)
    assert result.startswith("stopped by Ctrl-C during the move") and ctl.state == 4


def test_fold_speed_default_20_and_capped(tmp_path, monkeypatch, capsys):
    site = tmp_path / "arm_site.json"
    site.write_text(json.dumps(dict(floor_z_mm=-1000.0, mount="forward", forward_start_joints=FORWARD,
                                    fold_joints=FOLD, fold_mount="forward")))
    fake_sdk(monkeypatch, FORWARD, [-90.4, -7.6, 1.7])
    monkeypatch.setattr(teleop.Keyboard, "poll", lambda self: "")
    assert run_main(monkeypatch, tmp_path, "--fold") == 0
    assert "20 deg/s" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, "--fold", "--fold-speed", "45")
    assert "at most 30" in capsys.readouterr().err
