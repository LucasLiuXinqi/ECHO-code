"""Thumb-clearance sequencing and failure cleanup for hand calibration."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from echo.calibration_motion import clearance_poses_for, hold_thumb_for_joint
from echo.motorbus import HLSBus, MotorBusError
from echo.motorconfig import MotorConfigError


CONFIG = {
    "defaults": {"current_limit": 100},
    "motors": [
        {"name": "thumb", "servo_id": 3, "motor_open_position": 300, "motor_closed_position": 500},
        {"name": "index_main", "servo_id": 1},
        {"name": "ring_main", "servo_id": 2},
    ],
}


class Bus:
    dry_run = False

    def __init__(self, follows=True):
        self.position = 400
        self.enabled = False
        self.commands = []
        self.current_limits = []
        self.follows = follows

    def ping(self, sid):
        return sid == 3

    def read_pos_speed(self, sid):
        assert sid == 3
        return self.position, 0

    def set_mode(self, sid, mode):
        assert sid == 3

    def enable_torque(self, sid, enabled):
        assert sid == 3
        self.enabled = enabled

    def write_position(self, sid, position, *, limit, **settings):
        assert sid == 3
        assert limit.contains(position)
        self.commands.append(position)
        self.current_limits.append(settings["torque"])
        if self.follows:
            self.position = position


@pytest.mark.parametrize("joint,target,pose", [("index_main", 500, "CLOSED"), ("ring_main", 300, "OPEN")])
def test_positions_correct_thumb_endpoint_and_holds_until_exit(joint, target, pose):
    bus = Bus()
    with hold_thumb_for_joint(bus, CONFIG, joint) as clearance:
        assert clearance["pose"] == pose
        assert bus.position == target
        assert bus.enabled
        assert bus.commands == [400, target]
    assert not bus.enabled


def test_releases_thumb_when_finger_calibration_fails():
    bus = Bus()
    with pytest.raises(RuntimeError, match="finger fault"):
        with hold_thumb_for_joint(bus, CONFIG, "index_main"):
            raise RuntimeError("finger fault")
    assert not bus.enabled


def test_missing_thumb_endpoints_prevent_any_motion():
    cfg = deepcopy(CONFIG)
    cfg["motors"][0]["motor_closed_position"] = None
    bus = Bus()
    with pytest.raises(MotorConfigError):
        with hold_thumb_for_joint(bus, cfg, "index_main"):
            pytest.fail("must not begin finger calibration")
    assert bus.commands == []
    assert not bus.enabled


def test_thumb_calibration_does_not_position_itself():
    bus = Bus()
    with hold_thumb_for_joint(bus, CONFIG, "thumb") as clearance:
        assert clearance is None
    assert bus.commands == []


def test_stalled_thumb_aborts_before_finger_and_releases():
    bus = Bus(follows=False)
    with pytest.raises(MotorBusError, match="failed to reach"):
        with hold_thumb_for_joint(bus, CONFIG, "ring_main", timeout_s=0.01):
            pytest.fail("must not begin finger calibration")
    assert not bus.enabled


def test_outside_thumb_limits_prevents_torque_enable():
    bus = Bus()
    bus.position = 700
    with pytest.raises(MotorConfigError, match="outside"):
        with hold_thumb_for_joint(bus, CONFIG, "ring_main"):
            pytest.fail("must not begin finger calibration")
    assert bus.commands == []
    assert not bus.enabled


def test_dry_run_uses_valid_thumb_position_without_readback():
    bus = HLSBus("/dev/null", dry_run=True)
    with hold_thumb_for_joint(bus, CONFIG, "index_main") as clearance:
        assert clearance["target"] == 500


def test_duplicate_thumb_and_finger_ids_prevent_motion():
    cfg = deepcopy(CONFIG)
    cfg["motors"][1]["servo_id"] = 3
    bus = Bus()
    with pytest.raises(MotorConfigError, match="same servo ID"):
        with hold_thumb_for_joint(bus, cfg, "index_main"):
            pytest.fail("must not begin finger calibration")
    assert bus.commands == []


def test_thumb_current_override_is_used_for_clearance():
    bus = Bus()
    with hold_thumb_for_joint(bus, CONFIG, "index_main", current_limit=600):
        assert set(bus.current_limits) == {600}


def test_invalid_thumb_current_prevents_motion():
    bus = Bus()
    with pytest.raises(ValueError, match="thumb current limit"):
        with hold_thumb_for_joint(bus, CONFIG, "index_main", current_limit=-1):
            pytest.fail("must not begin calibration")
    assert bus.commands == []


def test_six_count_endpoint_error_is_accepted():
    class OffsetBus(Bus):
        def write_position(self, sid, position, **kwargs):
            super().write_position(sid, position, **kwargs)
            self.position = position - 6

    bus = OffsetBus()
    with hold_thumb_for_joint(bus, CONFIG, "index_main"):
        assert bus.position == 494
        assert bus.enabled


class MultiBus:
    dry_run = False

    def __init__(self, fail_main=False):
        self.positions = {1: 1800, 2: 1600, 3: 400}
        self.enabled = set()
        self.commands = []
        self.fail_main = fail_main

    def ping(self, sid):
        return True

    def read_pos_speed(self, sid):
        return self.positions[sid], 0

    def set_mode(self, sid, mode):
        pass

    def enable_torque(self, sid, enabled):
        if enabled:
            self.enabled.add(sid)
        else:
            self.enabled.discard(sid)

    def write_position(self, sid, position, *, limit, **settings):
        assert limit.contains(position)
        if self.fail_main and sid in (1, 2):
            raise MotorBusError("main fault")
        self.commands.append((sid, position, settings["torque"]))
        self.positions[sid] = position


def tip_config():
    cfg = deepcopy(CONFIG)
    cfg["motors"][1].update(motor_open_position=700, motor_closed_position=1900, current_limit=200)
    cfg["motors"][2].update(motor_open_position=2800, motor_closed_position=1500, current_limit=300)
    cfg["motors"].extend([{"name": "index_tip", "servo_id": 5}, {"name": "ring_tip", "servo_id": 4}])
    return cfg


@pytest.mark.parametrize("joint,thumb_target,main_id,main_target", [
    ("index_tip", 500, 1, 700), ("ring_tip", 300, 2, 2800),
])
def test_tip_holds_thumb_and_corresponding_main_open(joint, thumb_target, main_id, main_target):
    bus = MultiBus()
    with hold_thumb_for_joint(bus, tip_config(), joint, current_limit=600):
        assert bus.positions[3] == thumb_target
        assert bus.positions[main_id] == main_target
        assert bus.enabled == {3, main_id}
        assert [sid for sid, _, _ in bus.commands] == [3, 3, main_id, main_id]
        assert all(torque == 600 for sid, _, torque in bus.commands if sid == 3)
        assert all(torque != 600 for sid, _, torque in bus.commands if sid == main_id)
    assert not bus.enabled


def test_tip_missing_main_calibration_prevents_all_motion():
    cfg = tip_config()
    cfg["motors"][1]["motor_open_position"] = None
    bus = MultiBus()
    with pytest.raises(MotorConfigError, match="BOTH index_main endpoints"):
        with hold_thumb_for_joint(bus, cfg, "index_tip"):
            pytest.fail("must not start tip calibration")
    assert bus.commands == []


def test_main_positioning_failure_releases_thumb():
    bus = MultiBus(fail_main=True)
    with pytest.raises(MotorBusError, match="main fault"):
        with hold_thumb_for_joint(bus, tip_config(), "index_tip"):
            pytest.fail("must not start tip calibration")
    assert not bus.enabled


def test_clearance_rules_cover_both_tip_joints():
    assert clearance_poses_for("index_tip") == [("thumb", "CLOSED"), ("index_main", "OPEN")]
    assert clearance_poses_for("ring_tip") == [("thumb", "OPEN"), ("ring_main", "OPEN")]


@pytest.mark.parametrize("keys,expected", [([10, 10], [500, 300]), ([ord("q")], [])])
def test_endpoint_tool_prepares_and_holds_thumb_or_cancels(monkeypatch, keys, expected):
    from calibration import calibrate_motors as tool

    class SessionBus(Bus):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def ping(self, sid):
            return True

    class Screen:
        def __init__(self):
            self.keys = iter(keys)

        def keypad(self, enabled):
            pass

        def nodelay(self, enabled):
            pass

        def erase(self):
            pass

        def addstr(self, *args):
            pass

        def refresh(self):
            pass

        def getch(self):
            return next(self.keys)

    bus = SessionBus()
    positions = []

    def jog(screen, actual_bus, *args):
        assert actual_bus.enabled
        positions.append(actual_bus.position)
        return True

    monkeypatch.setattr(tool.curses, "curs_set", lambda value: None)
    monkeypatch.setattr(tool, "HLSBus", lambda *args, **kwargs: bus)
    monkeypatch.setattr(tool, "jog_one_motor", jog)
    cfg = deepcopy(CONFIG)
    cfg["serial"] = {"port": "/dev/fake"}
    args = SimpleNamespace(port=None, baud=None, dry_run=False, speed=60, acc=40, current_limit=None)
    tool.run(Screen(), args, cfg, Path("/unused.yaml"), ["index_main", "ring_main"])
    assert positions == expected
    assert not bus.enabled
    if not expected:
        assert bus.commands == []
