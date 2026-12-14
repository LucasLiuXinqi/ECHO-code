"""Tests for the hand controller.

The safety behaviour is what matters here: the controller must never command a
joint outside its calibrated range, must ramp rather than lunge, and must stop
driving a joint whose target has gone stale. Those are checked directly against
a fake bus rather than inferred from the code.

No hardware and no pyserial: the bus is faked.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from echo.controller import (  # noqa: E402
    ControllerError,
    FourBarLinkage,
    HandController,
    MotorConfig,
    parse_motors,
)
from echo.motorbus import MotorBusError, NoReplyError  # noqa: E402
from echo.motorconfig import MotorConfigError  # noqa: E402


class FakeBus:
    """Records what the controller would have sent, and answers reads."""

    dry_run = False

    def __init__(self, positions: dict[int, int] | None = None) -> None:
        self.positions = dict(positions or {})
        self.writes: list[tuple[int, int]] = []
        self.torque: dict[int, bool] = {}
        self.modes: dict[int, int] = {}
        self.torque_limits: dict[int, int] = {}
        self.byte_writes: list[tuple[int, int, int]] = []
        self.closed = False
        self.fail_ids: set[int] = set()
        self.unreachable_ids: set[int] = set()

    def ping(self, servo_id: int) -> bool:
        return servo_id not in self.unreachable_ids

    def read_pos_speed(self, servo_id: int) -> tuple[int, int]:
        if servo_id in self.fail_ids:
            raise NoReplyError(f"no reply from {servo_id}")
        return self.positions.get(servo_id, 0), 0

    def set_mode(self, servo_id: int, mode: int) -> None:
        self.modes[servo_id] = mode

    def enable_torque(self, servo_id: int, enable: bool) -> None:
        self.torque[servo_id] = enable

    def set_torque_limit(self, servo_id: int, limit: int) -> None:
        self.torque_limits[servo_id] = limit

    def write_byte(self, servo_id: int, address: int, value: int) -> None:
        self.byte_writes.append((servo_id, address, value))

    def write_position(self, servo_id, position, speed=0, acc=0, torque=0, limit=None):
        if servo_id in self.fail_ids:
            raise MotorBusError(f"write failed on {servo_id}")
        if limit is not None and not limit.contains(position):
            raise ValueError(f"{position} outside {limit.low}..{limit.high}")
        self.writes.append((servo_id, position))
        self.positions[servo_id] = position
        return position

    def close(self) -> None:
        self.closed = True


def make_motor(**overrides) -> MotorConfig:
    """A joint that opens at 1000 counts and closes at 2000."""
    base = dict(
        name="index_main",
        finger_id=1,
        servo_id=2,
        model="HLS3930M",
        enabled=True,
        joint_open_rad=0.0,
        joint_closed_rad=1.0,
        motor_open_position=1000,
        motor_closed_position=2000,
        speed=240,
        acc=180,
        current_limit=500,
        max_step_counts=100,
        deadband_counts=3,
    )
    base.update(overrides)
    return MotorConfig(**base)


# --- angle <-> counts -------------------------------------------------------


def test_endpoints_map_exactly():
    motor = make_motor()
    assert motor.joint_rad_to_counts(0.0) == 1000
    assert motor.joint_rad_to_counts(1.0) == 2000
    assert motor.joint_rad_to_counts(0.5) == 1500


def test_targets_beyond_endpoints_are_clamped_not_extrapolated():
    motor = make_motor()
    assert motor.joint_rad_to_counts(5.0) == 2000
    assert motor.joint_rad_to_counts(-5.0) == 1000


def test_reversed_joint_where_counts_fall_as_it_closes():
    """open > closed is normal for half the joints on this hand."""
    motor = make_motor(motor_open_position=3896, motor_closed_position=1411)
    assert motor.joint_rad_to_counts(0.0) == 3896
    assert motor.joint_rad_to_counts(1.0) == 1411
    assert motor.limit.low == 1411 and motor.limit.high == 3896
    # and a target past the closed end still lands inside the range
    assert motor.limit.contains(motor.joint_rad_to_counts(9.0))


def test_counts_to_angle_round_trips():
    motor = make_motor()
    for angle in (0.0, 0.25, 0.5, 0.75, 1.0):
        counts = motor.joint_rad_to_counts(angle)
        assert motor.counts_to_joint_rad(counts) == pytest.approx(angle, abs=1e-3)


def test_counts_outside_range_report_as_an_endpoint():
    """Documented behaviour: clamped, not extrapolated past the endpoint."""
    motor = make_motor()
    assert motor.counts_to_joint_rad(500) == pytest.approx(0.0)
    assert motor.counts_to_joint_rad(4000) == pytest.approx(1.0)


# --- four-bar linkage -------------------------------------------------------


# A well-conditioned crank-rocker, working range centred on the rocker
# perpendicular to the ground link. The numbers in motors.example.yaml are NOT
# usable here: that entry has `joint_offset_x_mm: null` (the geometry was never
# finished) and its crank/rocker/rod lengths put the mechanism exactly on a
# change point, where s + l = p + q and the two branches meet.
LINKAGE_OPEN_RAD = math.pi / 2 - 0.3
LINKAGE_CLOSED_RAD = math.pi / 2 + 0.3


def linkage(**overrides) -> FourBarLinkage:
    base = dict(
        servo_crank_radius_mm=7.0,
        joint_rocker_radius_mm=10.0,
        rod_length_mm=30.0,
        joint_offset_x_mm=30.0,
        joint_offset_y_mm=0.0,
        inverse_branch=1,
        forward_branch=-1,
    )
    base.update(overrides)
    return FourBarLinkage(**base)


def test_linkage_forward_inverts_inverse():
    geometry = linkage()
    for theta_joint in (LINKAGE_OPEN_RAD, math.pi / 2, LINKAGE_CLOSED_RAD):
        theta_servo = geometry.inverse_servo_angle(theta_joint)
        assert geometry.forward_joint_angle(theta_servo) == pytest.approx(
            theta_joint, abs=1e-9
        )


def test_linkage_branch_choice_changes_the_solution():
    """The two assembly branches are both valid maths, one matches the build."""
    up = linkage()
    down = linkage(inverse_branch=-1)
    theta = math.pi / 2
    assert up.inverse_servo_angle(theta) != pytest.approx(down.inverse_servo_angle(theta))


def test_forward_angle_is_wrapped_into_a_usable_range():
    """atan2 + acos can land a full turn away from the input angle."""
    geometry = linkage()
    for theta_joint in (LINKAGE_OPEN_RAD, LINKAGE_CLOSED_RAD):
        recovered = geometry.forward_joint_angle(
            geometry.inverse_servo_angle(theta_joint)
        )
        assert -math.pi < recovered <= math.pi


def test_inconsistent_branch_flags_are_rejected():
    """Mismatched flags mirror the motion instead of failing, so catch them."""
    with pytest.raises(MotorConfigError, match="branch flags are inconsistent"):
        make_motor(
            joint_open_rad=LINKAGE_OPEN_RAD,
            joint_closed_rad=LINKAGE_CLOSED_RAD,
            linkage=linkage(forward_branch=1),
        )


def test_unreachable_geometry_raises_rather_than_returning_nonsense():
    unreachable = FourBarLinkage(
        servo_crank_radius_mm=1.0,
        joint_rocker_radius_mm=1.0,
        rod_length_mm=500.0,  # rod far too long to close the loop
        joint_offset_x_mm=10.0,
        joint_offset_y_mm=0.0,
    )
    with pytest.raises(ControllerError, match="unreachable"):
        unreachable.inverse_servo_angle(0.0)


def test_unreachable_linkage_fails_at_construction_not_mid_motion():
    with pytest.raises(ControllerError):
        make_motor(
            linkage=FourBarLinkage(
                servo_crank_radius_mm=1.0,
                joint_rocker_radius_mm=1.0,
                rod_length_mm=500.0,
                joint_offset_x_mm=10.0,
                joint_offset_y_mm=0.0,
            )
        )


def test_linkage_joint_still_maps_endpoints_to_endpoints():
    motor = make_motor(
        joint_open_rad=LINKAGE_OPEN_RAD,
        joint_closed_rad=LINKAGE_CLOSED_RAD,
        linkage=linkage(),
    )
    assert motor.joint_rad_to_counts(LINKAGE_OPEN_RAD) == 1000
    assert motor.joint_rad_to_counts(LINKAGE_CLOSED_RAD) == 2000
    assert motor.counts_to_joint_rad(1000) == pytest.approx(LINKAGE_OPEN_RAD, abs=1e-6)
    assert motor.counts_to_joint_rad(2000) == pytest.approx(LINKAGE_CLOSED_RAD, abs=1e-6)


def test_linkage_joint_is_nonlinear_between_its_endpoints():
    """The whole point of the linkage: counts are not proportional to angle."""
    motor = make_motor(
        joint_open_rad=LINKAGE_OPEN_RAD,
        joint_closed_rad=LINKAGE_CLOSED_RAD,
        linkage=linkage(),
    )
    midpoint_rad = (LINKAGE_OPEN_RAD + LINKAGE_CLOSED_RAD) / 2
    assert motor.joint_rad_to_counts(midpoint_rad) != 1500


# --- config validation ------------------------------------------------------


def test_identical_endpoints_rejected():
    with pytest.raises(MotorConfigError, match="identical"):
        make_motor(motor_open_position=1500, motor_closed_position=1500)


def test_range_outside_servo_counts_rejected():
    with pytest.raises(MotorConfigError, match="outside"):
        make_motor(motor_open_position=100, motor_closed_position=5000)


def test_identical_joint_angles_rejected():
    with pytest.raises(MotorConfigError, match="must differ"):
        make_motor(joint_open_rad=0.5, joint_closed_rad=0.5)


def minimal_cfg() -> dict:
    return {
        "defaults": {
            "speed": 240,
            "acc": 180,
            "current_limit": 350,
            "max_step_counts": 220,
            "deadband_counts": 3,
        },
        "motors": [
            {
                "name": "thumb",
                "finger_id": 3,
                "servo_id": 3,
                "joint_open_rad": 0.0,
                "joint_closed_rad": 1.0,
                "motor_open_position": 1779,
                "motor_closed_position": 2274,
            },
            {
                "name": "index_tip",
                "finger_id": 4,
                "servo_id": 5,
                "current_limit": 300,
                "joint_open_rad": 0.0,
                "joint_closed_rad": 1.0,
                "motor_open_position": 3896,
                "motor_closed_position": 1411,
            },
        ],
    }


def test_defaults_merge_and_per_motor_overrides_win():
    motors = {m.name: m for m in parse_motors(minimal_cfg())}
    assert motors["thumb"].current_limit == 350  # from defaults
    assert motors["index_tip"].current_limit == 300  # overridden
    assert motors["thumb"].speed == 240


def test_duplicate_servo_id_rejected():
    cfg = minimal_cfg()
    cfg["motors"][1]["servo_id"] = 3
    with pytest.raises(MotorConfigError, match="duplicate servo_id"):
        parse_motors(cfg)


def test_duplicate_name_rejected():
    cfg = minimal_cfg()
    cfg["motors"][1]["name"] = "thumb"
    with pytest.raises(MotorConfigError, match="duplicate motor name"):
        parse_motors(cfg)


def test_disabled_linkage_block_is_ignored():
    cfg = minimal_cfg()
    cfg["motors"][0]["linkage"] = {"enabled": False, "type": "four_bar"}
    assert parse_motors(cfg)[0].linkage is None


def test_enabled_linkage_missing_geometry_is_rejected():
    cfg = minimal_cfg()
    cfg["motors"][0]["linkage"] = {"enabled": True, "servo_crank_radius_mm": 7.0}
    with pytest.raises(MotorConfigError, match="required"):
        parse_motors(cfg)


# --- controller behaviour ---------------------------------------------------


def make_controller(**kwargs) -> tuple[HandController, FakeBus]:
    motor = make_motor()
    bus = FakeBus({2: 1000})
    controller = HandController([motor], bus, **kwargs)
    controller.open()
    return controller, bus


def test_starts_disarmed_and_sends_nothing():
    controller, bus = make_controller()
    assert controller.armed is False
    controller.set_joint_targets({"index_main": 1.0})
    assert controller.update() == 0
    assert bus.writes == []


def test_large_jump_is_ramped_not_lunged():
    controller, bus = make_controller()
    controller.arm()
    controller.set_joint_targets({"index_main": 1.0})  # 1000 -> 2000 counts

    for _ in range(20):
        controller.update(now_s=0.0)

    # max_step_counts is 100, so the first write must be a step, not the target
    assert bus.writes[0][1] == 1100
    steps = [position for _, position in bus.writes]
    assert max(b - a for a, b in zip(steps, steps[1:])) <= 100
    assert steps[-1] == 2000


def test_never_commands_outside_the_calibrated_range():
    controller, bus = make_controller()
    controller.arm()
    controller.set_joint_targets({"index_main": 99.0})
    for _ in range(50):
        controller.update(now_s=0.0)
    assert all(1000 <= position <= 2000 for _, position in bus.writes)


def test_deadband_suppresses_redundant_traffic():
    controller, bus = make_controller()
    controller.arm()
    # 2 counts away, inside the 3-count deadband
    controller.set_motor_targets({"index_main": 1002})
    assert controller.update(now_s=0.0) == 0
    assert bus.writes == []


def test_stale_target_stops_being_commanded():
    controller, bus = make_controller(input_timeout_s=0.5)
    controller.arm()
    controller.set_joint_targets({"index_main": 1.0}, now_s=0.0)

    assert controller.update(now_s=0.1) == 1
    assert controller.update(now_s=10.0) == 0  # target went stale
    assert len(bus.writes) == 1


def test_timeout_can_be_disabled_for_local_control():
    controller, bus = make_controller(input_timeout_s=None)
    controller.arm()
    controller.set_joint_targets({"index_main": 1.0}, now_s=0.0)
    assert controller.update(now_s=10_000.0) == 1


def test_unknown_joint_names_are_ignored():
    controller, _ = make_controller()
    controller.arm()
    controller.set_joint_targets({"nonexistent": 1.0})
    assert controller.update(now_s=0.0) == 0


def test_disabled_joint_is_never_commanded():
    motor = make_motor(enabled=False)
    bus = FakeBus({2: 1000})
    controller = HandController([motor], bus)
    controller.open()
    controller.arm()
    controller.set_joint_targets({"index_main": 1.0})
    assert controller.update(now_s=0.0) == 0
    assert bus.writes == []


def test_refuses_to_start_with_a_joint_outside_its_range():
    motor = make_motor()
    bus = FakeBus({2: 2500})  # resting past the closed endpoint
    controller = HandController([motor], bus)
    with pytest.raises(ControllerError, match="outside the calibrated"):
        controller.open()


def test_outside_range_start_can_be_overridden_deliberately():
    motor = make_motor()
    bus = FakeBus({2: 2500})
    controller = HandController([motor], bus, allow_start_outside_limits=True)
    controller.open()
    assert controller.states["index_main"].present_position == 2500


def test_unreachable_servo_names_itself():
    motor = make_motor()
    bus = FakeBus({2: 1000})
    bus.unreachable_ids = {2}
    controller = HandController([motor], bus)
    with pytest.raises(ControllerError, match="did not answer"):
        controller.open()


def test_one_failing_servo_does_not_stop_the_others():
    good = make_motor(name="thumb", servo_id=3)
    bad = make_motor(name="index_main", servo_id=2)
    bus = FakeBus({2: 1000, 3: 1000})
    controller = HandController([good, bad], bus)
    controller.open()
    controller.arm()
    bus.fail_ids = {2}

    controller.set_joint_targets({"thumb": 1.0, "index_main": 1.0}, now_s=0.0)
    sent = controller.update(now_s=0.0)

    assert sent == 1  # the healthy joint still moved
    assert controller.states["index_main"].command_errors == 1
    assert "command failed" in controller.states["index_main"].last_error
    assert controller.states["thumb"].last_error == ""


def test_arming_resyncs_to_where_the_hand_actually_is():
    """While disarmed the hand can be moved by hand; arming must not snap it."""
    controller, bus = make_controller()
    bus.positions[2] = 1600
    controller.arm()
    assert controller.states["index_main"].commanded_target == 1600
    assert bus.torque[2] is True


def test_close_releases_torque_by_default():
    controller, bus = make_controller()
    controller.arm()
    controller.close()
    assert bus.torque[2] is False
    assert bus.closed is True


def test_close_can_leave_the_grip_held():
    controller, bus = make_controller(disable_torque_on_shutdown=False)
    controller.arm()
    controller.close()
    assert bus.torque[2] is True
    assert bus.closed is True


def test_context_manager_closes_on_exception():
    motor = make_motor()
    bus = FakeBus({2: 1000})
    with pytest.raises(RuntimeError, match="boom"):
        with HandController([motor], bus):
            raise RuntimeError("boom")
    assert bus.closed is True


def test_tuning_writes_go_to_volatile_sram_registers():
    motor = make_motor(torque_limit=200, pid={"kp": 32, "kd": 30, "ki": 1})
    bus = FakeBus({2: 1000})
    controller = HandController([motor], bus, apply_runtime_tuning=True)
    controller.open()
    assert bus.torque_limits[2] == 200
    # 50/51/52 are SRAM; 21/22/23 would be the EEPROM copies
    assert bus.byte_writes == [(2, 50, 32), (2, 51, 30), (2, 52, 1)]


def test_tuning_skips_the_hls_pid_registers_on_an_sts_servo():
    # The STS3215 thumb (2026-10-23) has no PID at 50-52; only the torque limit applies.
    class StsBus(FakeBus):
        def is_sts(self, servo_id):
            return True

    motor = make_motor(torque_limit=200, pid={"kp": 32, "kd": 30, "ki": 1})
    bus = StsBus({2: 1000})
    HandController([motor], bus, apply_runtime_tuning=True).open()
    assert bus.torque_limits[2] == 200
    assert bus.byte_writes == []


# --- dry run ----------------------------------------------------------------


def test_dry_run_needs_no_bus_and_seeds_a_sane_pose():
    controller = HandController([make_motor()])
    controller.open()
    assert controller.dry_run is True
    assert controller.states["index_main"].present_position == 1000

    controller.arm()
    controller.set_joint_targets({"index_main": 1.0})
    assert controller.update(now_s=0.0) == 1
    assert controller.states["index_main"].commanded_target == 1100


def test_dry_run_bus_is_treated_as_dry_run():
    """A bus in dry-run answers reads with zeros, which is not a real pose."""

    class DryBus(FakeBus):
        dry_run = True

    controller = HandController([make_motor()], DryBus())
    controller.open()  # must not raise on the fabricated position 0
    assert controller.states["index_main"].present_position == 1000


def test_diagnostics_report_why_a_joint_is_not_moving():
    controller, _ = make_controller()
    report = {entry["name"]: entry for entry in controller.diagnostics()}
    assert report["index_main"]["message"] == "waiting for a joint target"

    controller.set_joint_targets({"index_main": 1.0}, now_s=0.0)
    report = {e["name"]: e for e in controller.diagnostics(now_s=0.0)}
    assert report["index_main"]["message"] == "disarmed"

    controller.arm()
    report = {e["name"]: e for e in controller.diagnostics(now_s=10.0)}
    assert report["index_main"]["message"] == "joint target is stale; holding position"
    assert report["index_main"]["level"] == 1


def test_joint_angles_reflect_present_counts():
    controller, bus = make_controller()
    bus.positions[2] = 1500
    controller.read_states()
    assert controller.joint_angles()["index_main"] == pytest.approx(0.5, abs=1e-3)
