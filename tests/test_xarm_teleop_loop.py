"""The armed teleop loop (xarm_slam_teleop.main with --arm) end to end against fakes: a code check, no arm, no SLAM.

The fake arm moves instantly to each target; its IK is the made-up j7 slope of test_xarm_j7_limit (-0.84 deg of j7
per degree of tool yaw). The glove turns steadily about the IMU axis that the lab's glove mapping puts on the robot's
up, so the tool yaws until j7 meets its limit."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleoperation"))
sys.path.insert(0, str(ROOT / "tests"))
import xarm_slam_teleop as teleop  # noqa: E402
from test_xarm_j7_limit import fake_ik  # noqa: E402

M_LAB = [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]]       # teleop_logs/glove_mapping.json, 2026-10-24
START = [320.8, 41.3, 125.5, math.pi, 0.0, math.pi / 2]             # j7 -82.8 under fake_ik


class FakeArm:
    def __init__(self, ip, tcp_load=None):
        self.tcp, self.sent, self.stopped, self.j7_min = np.array(START), [], None, teleop.J7_MIN_DEG

    def go_to_start(self, j7_offset_deg, confirm):
        pass

    def go_online(self):
        pass

    def position(self):
        return self.tcp.copy()

    def actual(self):
        return self.tcp.tolist()

    def joints_deg(self):
        return fake_ik(self.tcp)

    def predict(self, pose):
        return fake_ik(pose)

    def check(self):
        return "j7 at the limit" if teleop.j7_past_limit(self.joints_deg(), self.j7_min) else None

    def move(self, target, speed, acc):
        self.tcp = np.asarray(target, dtype=float).copy()
        self.sent.append(self.tcp.copy())

    def stop(self, reason):
        self.stopped = reason


def datagrams(n=300, deg_per_frame=0.2):
    """The glove turning about IMU -x (the robot's up under M_LAB) from the identity orientation."""
    out = []
    for k in range(n):
        h = math.radians(deg_per_frame * k) / 2
        out.append(dict(t_ns=k * 33_000_000, state=2, imu=True, valid=True, map=0, rev=3, resets=0, age_ms=30.0,
                        p=[0.0, 0.0, 0.0], q=[-math.sin(h), 0.0, 0.0, math.cos(h)], qi=[0.0, 0.0, 0.0, 1.0]))
    return out


def run_teleop(tmp_path, monkeypatch, site=None, argv=(), feed=None):
    """main() with --arm against FakeArm, the scripted glove feed and Enter once; returns (arm, log records)."""
    (tmp_path / "arm_site.json").write_text(json.dumps(dict(floor_z_mm=50.0, floor_recorded_utc="test", **(site or {}))))
    (tmp_path / "glove_mapping.json").write_text(json.dumps(dict(M=M_LAB, robot_forward="+y", created_utc="test",
                                                                 forward_axis="-y", up_axis="-x")))
    feed = datagrams() if feed is None else feed
    arms, rx_box = [], []

    class FakeRx:
        def __init__(self, address):
            self.latest, self.received_at, self.count = None, None, 0

        def poll(self):
            if self.count >= len(feed):
                return None
            msg = feed[self.count]
            self.count += 1
            self.latest, self.received_at = msg, time.monotonic()
            return msg

    class FakeKeyboard:
        calls = 0

        def poll(self):
            FakeKeyboard.calls += 1
            if FakeKeyboard.calls == 1:
                return ""                                             # Enter: engage
            return "q" if rx_box[0].count >= len(feed) else None

    monkeypatch.setattr(teleop, "PoseReceiver", lambda address: rx_box.append(FakeRx(address)) or rx_box[0])
    monkeypatch.setattr(teleop, "Keyboard", FakeKeyboard)
    monkeypatch.setattr(teleop, "XArm", lambda ip, load: arms.append(FakeArm(ip, load)) or arms[0])
    monkeypatch.setattr(sys, "argv", ["xarm_slam_teleop.py", "--arm", "--no-start-move", "--log", str(tmp_path),
                                      "--slam-control", "", "--speed", "100", *argv])
    assert teleop.main() == 0
    log = [json.loads(line) for line in next(tmp_path.glob("teleop_*.jsonl")).open()]
    return arms[0], log


def test_turning_into_the_limit(tmp_path, monkeypatch, capsys):
    arm, log = run_teleop(tmp_path, monkeypatch)
    assert arm.stopped == "operator quit"
    j7_sent = [fake_ik(c)[6] for c in arm.sent]
    assert len(j7_sent) > 200
    assert min(j7_sent) >= teleop.J7_MIN_DEG + teleop.J7_PLAN_MARGIN_DEG     # never sent past the limit
    assert min(j7_sent) < teleop.J7_MIN_DEG + 3.0                             # it did turn up to it
    cmds = [r for r in log if r["kind"] == "cmd"]
    assert all(len(r["pred"]) == 7 and len(r["joints"]) == 7 for r in cmds)
    assert any(r["kind"] == "j7_limit" and r["state"] == "turn held" for r in log)
    printed = [line for line in capsys.readouterr().out.splitlines() if "j7 limit:" in line or "released" in line]
    assert 1 <= len(printed) <= 3


def test_forward_mounting_has_no_j7_limit(tmp_path, monkeypatch, capsys):
    site = dict(mount="forward", forward_start_joints=[-22.4, 22.1, 11.9, 34.6, 77.0, 88.4, -82.8])
    arm, log = run_teleop(tmp_path, monkeypatch, site=site)
    assert arm.stopped == "operator quit"
    j7_sent = [fake_ik(c)[6] for c in arm.sent]
    assert min(j7_sent) < teleop.J7_MIN_DEG - 20.0                            # the same turn goes on past -110
    assert not any(r["kind"] == "hold" for r in log)
    assert next(r for r in log if r["kind"] == "start")["mount"] == "forward"
    out = capsys.readouterr().out
    assert "mount forward" in out and "j7 limit:" not in out


FORWARD_SITE = dict(mount="forward", forward_start_joints=[-22.4, 22.1, 11.9, 34.6, 77.0, 88.4, -82.8])


def no_controller_ik(self, pose):
    self.ik_code = 10
    return None


def test_forward_uses_the_model_where_the_controller_has_no_ik(tmp_path, monkeypatch):
    monkeypatch.setattr(FakeArm, "predict", no_controller_ik)
    monkeypatch.setattr(teleop, "model_ik", lambda pose, seed: fake_ik(pose))
    arm, log = run_teleop(tmp_path, monkeypatch, site=FORWARD_SITE)
    cmds = [r for r in log if r["kind"] == "cmd"]
    assert len(arm.sent) > 200 and not any(r["kind"] == "hold" for r in log)
    assert all(r["pred_src"] == "model" and r["ik_code"] == 10 for r in cmds)


def test_forward_holds_when_neither_has_ik(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(FakeArm, "predict", no_controller_ik)
    monkeypatch.setattr(teleop, "model_ik", lambda pose, seed: None)
    arm, log = run_teleop(tmp_path, monkeypatch, site=FORWARD_SITE)
    holds = [r for r in log if r["kind"] == "hold"]
    assert not arm.sent and len(holds) > 200 and all(r["reason"] == "no IK" and r["ik_code"] == 10 for r in holds)
    assert "no IK solution for the target: holding" in capsys.readouterr().out


def test_down_holds_on_the_controllers_no_ik(tmp_path, monkeypatch):
    monkeypatch.setattr(FakeArm, "predict", no_controller_ik)
    monkeypatch.setattr(teleop, "model_ik", lambda pose, seed: fake_ik(pose))
    arm, log = run_teleop(tmp_path, monkeypatch)
    assert not arm.sent and any(r["kind"] == "hold" for r in log)


def test_box_default_per_mounting(tmp_path, monkeypatch):
    for site, right in ((None, 150.0), (FORWARD_SITE, 250.0)):
        for f in tmp_path.glob("teleop_*.jsonl"):
            f.unlink()
        arm, log = run_teleop(tmp_path, monkeypatch, site=site, feed=datagrams(n=5))
        start = next(r for r in log if r["kind"] == "start")
        assert abs(start["box_hi"][0] - START[0] - right) < 1e-6 and abs(start["box_lo"][0] - START[0] + 150.0) < 1e-6


def test_model_ik_stays_near_the_seed():
    from xarm_sim import Kinematics
    kin = Kinematics()
    q0 = [-22.36, 21.99, 11.76, 34.18, 78.6, 88.43, 14.26]
    p = kin.fk(q0)
    q = teleop.model_ik(p + [5.0, 0, 0, 0, 0, 0], q0)
    assert q is not None and max(abs(a - b) for a, b in zip(q, q0)) < 5.0
    assert teleop.model_ik(p + [2000.0, 0, 0, 0, 0, 0], q0) is None                # out of reach
    assert teleop.model_ik(p + [5.0, 0, 0, 0, 0, 0], q0, max_change_deg=0.01) is None


def test_the_mounting_on_the_command_line_must_match_the_site(tmp_path, monkeypatch):
    import pytest
    with pytest.raises(SystemExit, match="says the hand is mounted down"):
        run_teleop(tmp_path, monkeypatch, argv=("--mount", "forward"))
