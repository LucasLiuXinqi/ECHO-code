"""Closed-loop position control for the five-joint hand.

This is the layer between "a joint angle in radians" and "counts written to a
servo over the bus". It owns the parts that keep the hardware safe:

* every command is clamped to the endpoints stage 2 measured,
* a single tick may move a joint at most `max_step_counts`, so a large target
  jump becomes a ramp rather than a lunge,
* the controller starts **disarmed** and refuses to command until `arm()`,
* a joint whose target has gone stale stops being commanded rather than
  continuing toward a value nobody is updating.

There is no transport in here -- no ROS, no sockets, no threads. You push
targets in with `set_joint_targets()` and call `update()` on whatever clock you
like. A ROS 2 node, a teleop loop, and a test all drive it the same way::

    with HandController.from_config() as hand:
        hand.arm()
        while True:
            hand.set_joint_targets({"index_main": 0.4})
            hand.update()
            time.sleep(1 / 75)

Angles are radians, and `joint_open_rad`/`joint_closed_rad` in the config define
what those radians mean for each joint -- they are a normalized travel
parameter, not an anatomical measurement.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from echo.motorbus import (
    MODE_SERVO,
    POSITION_MAX,
    POSITION_MIN,
    HLSBus,
    MotorBusError,
    PositionLimit,
)
from echo.motorconfig import (
    MotorConfigError,
    load_motor_config,
    param,
    resolve_baud,
    resolve_port,
)


#: Position PID in servo SRAM -- the live values, lost on power cycle.
#: Addresses 21-23 hold the EEPROM copies that are loaded into these at boot;
#: writing those persists the tuning and needs an EEPROM unlock, so this module
#: deliberately touches only the volatile set.
ADDR_POSITION_KP = 50
ADDR_POSITION_KD = 51
ADDR_POSITION_KI = 52


class ControllerError(RuntimeError):
    """Raised for runtime faults, as opposed to bad configuration."""


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def wrap_to_pi(angle: float) -> float:
    """Fold an angle into (-pi, pi]."""
    return -((-angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class FourBarLinkage:
    """Crank-rocker geometry relating servo angle to joint angle.

    Only needed for joints where the servo does not drive the joint through a
    proportional tendon. `index_main` is the one built this way; every other
    joint interpolates linearly between its endpoints.

    All lengths are millimetres in the joint's own frame: the servo crank is
    centred at the origin and the joint rocker at (offset_x, offset_y).

    A four-bar has two assembly branches -- elbow up and elbow down -- and the
    equations solve both. `inverse_branch` and `forward_branch` (+1/-1) pick the
    one your hardware is actually built in. Guessing wrong yields a mirrored
    motion that still looks mathematically valid, so verify against the physical
    linkage rather than trusting the numbers.
    """

    servo_crank_radius_mm: float
    joint_rocker_radius_mm: float
    rod_length_mm: float
    joint_offset_x_mm: float
    joint_offset_y_mm: float
    inverse_branch: int = 1
    forward_branch: int = 1

    def inverse_servo_angle(self, theta_joint: float) -> float:
        """Servo angle that places the joint at `theta_joint`. Radians."""
        bx = self.joint_offset_x_mm + self.joint_rocker_radius_mm * math.cos(theta_joint)
        by = self.joint_offset_y_mm + self.joint_rocker_radius_mm * math.sin(theta_joint)
        radius = math.hypot(bx, by)
        if radius <= 0.0:
            raise ControllerError("linkage inverse solution is singular (radius 0)")
        argument = (
            radius * radius
            + self.servo_crank_radius_mm * self.servo_crank_radius_mm
            - self.rod_length_mm * self.rod_length_mm
        ) / (2.0 * radius * self.servo_crank_radius_mm)
        if not -1.0 <= argument <= 1.0:
            raise ControllerError(
                f"linkage inverse solution unreachable (acos argument {argument:.4f}); "
                "the requested joint angle lies outside what this geometry can reach"
            )
        return math.atan2(by, bx) + self.inverse_branch * math.acos(argument)

    def forward_joint_angle(self, theta_servo: float) -> float:
        """Joint angle produced by servo angle `theta_servo`. Radians.

        The result is wrapped into (-pi, pi]. `atan2` and `acos` have different
        ranges, so their sum can land a full turn away from the angle that was
        fed to `inverse_servo_angle` -- without the wrap, a joint sitting at
        -0.4 rad reports as 5.88 rad and every consumer of the reported angle
        is wrong by 2*pi.
        """
        ax = self.servo_crank_radius_mm * math.cos(theta_servo)
        ay = self.servo_crank_radius_mm * math.sin(theta_servo)
        ux = ax - self.joint_offset_x_mm
        uy = ay - self.joint_offset_y_mm
        radius = math.hypot(ux, uy)
        if radius <= 0.0:
            raise ControllerError("linkage forward solution is singular (radius 0)")
        argument = (
            radius * radius
            + self.joint_rocker_radius_mm * self.joint_rocker_radius_mm
            - self.rod_length_mm * self.rod_length_mm
        ) / (2.0 * radius * self.joint_rocker_radius_mm)
        if not -1.0 <= argument <= 1.0:
            raise ControllerError(
                f"linkage forward solution unreachable (acos argument {argument:.4f})"
            )
        return wrap_to_pi(math.atan2(uy, ux) + self.forward_branch * math.acos(argument))


@dataclass
class MotorConfig:
    """One joint's entry from `motors.yaml`, with defaults already merged."""

    name: str
    finger_id: int
    servo_id: int
    model: str
    enabled: bool
    joint_open_rad: float
    joint_closed_rad: float
    motor_open_position: int
    motor_closed_position: int
    speed: int
    acc: int
    current_limit: int
    max_step_counts: int
    deadband_counts: int
    torque_limit: int | None = None
    pid: dict[str, int] | None = None
    linkage: FourBarLinkage | None = None

    # Servo angles corresponding to the joint endpoints, precomputed at
    # construction for linkage joints. Doing this once turns a per-tick pair of
    # trig solves into a subtraction, and -- more importantly -- surfaces an
    # unreachable geometry at startup instead of mid-motion.
    _servo_open_rad: float = field(default=0.0, repr=False)
    _servo_closed_rad: float = field(default=0.0, repr=False)

    @property
    def limit(self) -> PositionLimit:
        return PositionLimit(
            open_position=self.motor_open_position,
            closed_position=self.motor_closed_position,
        )

    def validate(self) -> None:
        if not self.name:
            raise MotorConfigError("motor name must not be empty")
        for positive in ("servo_id", "speed", "acc", "current_limit", "max_step_counts"):
            if getattr(self, positive) <= 0:
                raise MotorConfigError(f"{self.name}: {positive} must be positive")
        if self.deadband_counts < 0:
            raise MotorConfigError(f"{self.name}: deadband_counts must be non-negative")
        limit = self.limit
        if not POSITION_MIN <= limit.low or not limit.high <= POSITION_MAX:
            raise MotorConfigError(
                f"{self.name}: calibrated range [{limit.low}, {limit.high}] is outside "
                f"the servo's {POSITION_MIN}..{POSITION_MAX} counts"
            )
        if self.enabled and self.motor_open_position == self.motor_closed_position:
            raise MotorConfigError(
                f"{self.name}: enabled motor has identical open and closed positions; "
                "run calibrate_motors.py"
            )
        if math.isclose(self.joint_open_rad, self.joint_closed_rad):
            raise MotorConfigError(
                f"{self.name}: joint_open_rad and joint_closed_rad must differ"
            )

    def __post_init__(self) -> None:
        self.validate()
        if self.linkage is not None:
            self._servo_open_rad = self.linkage.inverse_servo_angle(self.joint_open_rad)
            self._servo_closed_rad = self.linkage.inverse_servo_angle(self.joint_closed_rad)
            if math.isclose(self._servo_open_rad, self._servo_closed_rad):
                raise MotorConfigError(
                    f"{self.name}: linkage maps both joint endpoints to the same servo "
                    "angle, so the joint cannot be commanded through it"
                )
            self._check_linkage_round_trip()

    def _check_linkage_round_trip(self) -> None:
        """Reject branch flags that disagree with each other.

        `inverse_branch` and `forward_branch` describe one physical assembly,
        but nothing stops the config from setting them inconsistently. When it
        does, both directions still return real numbers -- the joint just moves
        to the mirror of where it was told to, and reports a position that is
        not where it is. Commanding to counts is what actually drives the servo,
        so this is a safety check, not a cosmetic one.

        Round-tripping both endpoints catches it: with consistent flags, taking
        a joint angle to a servo angle and back is the identity.
        """
        assert self.linkage is not None
        for label, theta_joint in (
            ("joint_open_rad", self.joint_open_rad),
            ("joint_closed_rad", self.joint_closed_rad),
        ):
            recovered = self.linkage.forward_joint_angle(
                self.linkage.inverse_servo_angle(theta_joint)
            )
            if not math.isclose(recovered, theta_joint, abs_tol=1e-6):
                raise MotorConfigError(
                    f"{self.name}: linkage branch flags are inconsistent. Mapping "
                    f"{label}={theta_joint:.4f} rad through the linkage and back gives "
                    f"{recovered:.4f} rad. inverse_branch and forward_branch describe "
                    "the same physical assembly and must agree -- try flipping "
                    "forward_branch. If both settings fail, the geometry is near a "
                    "singularity at this endpoint and the linkage cannot be driven "
                    "through it safely."
                )

    def joint_rad_to_counts(self, joint_rad: float) -> int:
        """Joint angle -> servo counts, clamped to the calibrated range."""
        if self.linkage is not None:
            theta_servo = self.linkage.inverse_servo_angle(joint_rad)
            fraction = (theta_servo - self._servo_open_rad) / (
                self._servo_closed_rad - self._servo_open_rad
            )
        else:
            fraction = (joint_rad - self.joint_open_rad) / (
                self.joint_closed_rad - self.joint_open_rad
            )
        fraction = clamp(fraction, 0.0, 1.0)
        counts = self.motor_open_position + fraction * (
            self.motor_closed_position - self.motor_open_position
        )
        return int(round(clamp(counts, self.limit.low, self.limit.high)))

    def counts_to_joint_rad(self, counts: int) -> float:
        """Servo counts -> joint angle.

        The travel fraction is clamped to [0, 1], so a servo sitting outside its
        calibrated range reports as exactly open or exactly closed rather than
        extrapolating past an endpoint. Check `MotorState.present_position`
        against `limit` if you need to detect that case.
        """
        fraction = (counts - self.motor_open_position) / (
            self.motor_closed_position - self.motor_open_position
        )
        fraction = clamp(fraction, 0.0, 1.0)
        if self.linkage is not None:
            theta_servo = self._servo_open_rad + fraction * (
                self._servo_closed_rad - self._servo_open_rad
            )
            return self.linkage.forward_joint_angle(theta_servo)
        return self.joint_open_rad + fraction * (
            self.joint_closed_rad - self.joint_open_rad
        )


@dataclass
class MotorState:
    """Live state for one joint. Counts, not radians."""

    present_position: int | None = None
    present_speed: int | None = None
    desired_target: int | None = None
    commanded_target: int | None = None
    last_input_stamp_s: float | None = None
    commands_sent: int = 0
    command_errors: int = 0
    last_error: str = ""
    last_command_time_s: float = 0.0


def _parse_linkage(name: str, raw: Any) -> FourBarLinkage | None:
    """Build a linkage, or None when absent or explicitly disabled."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise MotorConfigError(f"{name}: linkage must be a YAML map")
    if not bool(raw.get("enabled", False)):
        return None

    required = (
        "servo_crank_radius_mm",
        "joint_rocker_radius_mm",
        "rod_length_mm",
        "joint_offset_x_mm",
        "joint_offset_y_mm",
    )
    for key in required:
        if raw.get(key) is None:
            raise MotorConfigError(f"{name}: linkage.{key} is required when enabled")
    branches = {}
    for key in ("inverse_branch", "forward_branch"):
        value = int(raw.get(key, 1))
        if value not in (-1, 1):
            raise MotorConfigError(f"{name}: linkage.{key} must be -1 or 1")
        branches[key] = value
    return FourBarLinkage(
        servo_crank_radius_mm=float(raw["servo_crank_radius_mm"]),
        joint_rocker_radius_mm=float(raw["joint_rocker_radius_mm"]),
        rod_length_mm=float(raw["rod_length_mm"]),
        joint_offset_x_mm=float(raw["joint_offset_x_mm"]),
        joint_offset_y_mm=float(raw["joint_offset_y_mm"]),
        **branches,
    )


def _require_int(cfg: dict[str, Any], motor: Mapping[str, Any], key: str, fallback: Any = None) -> int:
    value = param(cfg, motor, key, fallback)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotorConfigError(f"{motor.get('name')}: {key} must be numeric, got {value!r}")
    return int(round(value))


def _require_float(cfg: dict[str, Any], motor: Mapping[str, Any], key: str) -> float:
    value = param(cfg, motor, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MotorConfigError(f"{motor.get('name')}: {key} must be numeric, got {value!r}")
    return float(value)


def parse_motors(cfg: dict[str, Any]) -> list[MotorConfig]:
    """Turn the `motors:` list into validated configs, defaults merged in."""
    raw_motors = cfg.get("motors")
    if not isinstance(raw_motors, list) or not raw_motors:
        raise MotorConfigError("'motors' must be a non-empty list")

    motors: list[MotorConfig] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    for entry in raw_motors:
        if not isinstance(entry, Mapping):
            raise MotorConfigError("each motor entry must be a YAML map")
        name = str(entry.get("name", ""))

        pid = None
        raw_pid = param(cfg, entry, "pid", {})
        if raw_pid:
            if not isinstance(raw_pid, Mapping):
                raise MotorConfigError(f"{name}: pid must be a map")
            pid = {key: int(raw_pid.get(key, 0)) for key in ("kp", "kd", "ki")}

        raw_torque_limit = param(cfg, entry, "torque_limit", 0)
        motor = MotorConfig(
            name=name,
            finger_id=_require_int(cfg, entry, "finger_id", 0),
            servo_id=_require_int(cfg, entry, "servo_id"),
            model=str(param(cfg, entry, "model", "unknown")),
            enabled=bool(param(cfg, entry, "enabled", True)),
            joint_open_rad=_require_float(cfg, entry, "joint_open_rad"),
            joint_closed_rad=_require_float(cfg, entry, "joint_closed_rad"),
            motor_open_position=_require_int(cfg, entry, "motor_open_position"),
            motor_closed_position=_require_int(cfg, entry, "motor_closed_position"),
            speed=_require_int(cfg, entry, "speed"),
            acc=_require_int(cfg, entry, "acc"),
            current_limit=_require_int(cfg, entry, "current_limit"),
            max_step_counts=_require_int(cfg, entry, "max_step_counts"),
            deadband_counts=_require_int(cfg, entry, "deadband_counts", 0),
            torque_limit=int(raw_torque_limit) if raw_torque_limit else None,
            pid=pid,
            linkage=_parse_linkage(name, entry.get("linkage")),
        )
        if motor.name in seen_names:
            raise MotorConfigError(f"duplicate motor name: {motor.name}")
        if motor.servo_id in seen_ids:
            raise MotorConfigError(f"duplicate servo_id: {motor.servo_id}")
        seen_names.add(motor.name)
        seen_ids.add(motor.servo_id)
        motors.append(motor)
    return motors


class HandController:
    """Drives the hand's servos from joint-angle targets.

    Construct with `from_config()` in normal use. Use as a context manager so
    the bus is closed and torque released even when the caller raises.
    """

    def __init__(
        self,
        motors: Iterable[MotorConfig],
        bus: HLSBus | None = None,
        *,
        input_timeout_s: float | None = 0.5,
        allow_start_outside_limits: bool = False,
        apply_runtime_tuning: bool = False,
        disable_torque_on_disarm: bool = False,
        disable_torque_on_shutdown: bool = True,
    ) -> None:
        self.motors = list(motors)
        if not self.motors:
            raise MotorConfigError("no motors configured")
        #: None disables the staleness check entirely. Keep it on for anything
        #: driven by a remote source: if a teleop loop stalls, a joint should
        #: hold where it is rather than keep creeping toward a target nobody is
        #: refreshing any more.
        self.input_timeout_s = input_timeout_s
        self.allow_start_outside_limits = allow_start_outside_limits
        self.apply_runtime_tuning = apply_runtime_tuning
        self.disable_torque_on_disarm = disable_torque_on_disarm
        self.disable_torque_on_shutdown = disable_torque_on_shutdown

        self.bus = bus
        #: True when nothing can actually be read back from a servo -- either
        #: there is no bus at all, or the bus is itself in dry-run and answers
        #: every read with zeros. Both cases must skip the "where is the joint
        #: resting?" logic, because a fabricated position of 0 sits outside
        #: every calibrated range and would fail the startup safety check.
        self.dry_run = bus is None or bool(getattr(bus, "dry_run", False))
        self.armed = False
        self.states = {motor.name: MotorState() for motor in self.motors}
        self._by_name = {motor.name: motor for motor in self.motors}
        self._opened = False

    # -- construction ----------------------------------------------------

    @classmethod
    def from_config(
        cls,
        path: Path | None = None,
        *,
        port: str | None = None,
        baud: int | None = None,
        dry_run: bool | None = None,
        **kwargs: Any,
    ) -> HandController:
        """Build from `calibration/config/motors.yaml`.

        `dry_run=True` skips the serial port entirely: every joint reports its
        open position and commands are accounted but never sent. It is the way
        to exercise a teleop loop with no hardware attached.

        Explicit arguments always win over the config's `controller:` block.
        """
        cfg, _ = load_motor_config(path)
        motors = parse_motors(cfg)

        controller_cfg = cfg.get("controller") or {}
        # The config spells one of these with an `_on_start` suffix; the
        # constructor does not.
        for key, argument in (
            ("input_timeout_s", "input_timeout_s"),
            ("allow_start_outside_limits", "allow_start_outside_limits"),
            ("apply_runtime_tuning_on_start", "apply_runtime_tuning"),
            ("disable_torque_on_disarm", "disable_torque_on_disarm"),
            ("disable_torque_on_shutdown", "disable_torque_on_shutdown"),
        ):
            if key in controller_cfg and argument not in kwargs:
                kwargs[argument] = controller_cfg[key]

        if dry_run is None:
            dry_run = bool(controller_cfg.get("dry_run", False))

        bus = None
        if not dry_run:
            bus = HLSBus(resolve_port(cfg, port), baud=resolve_baud(cfg, baud))
        controller = cls(motors, bus, **kwargs)
        controller.open()
        return controller

    def open(self) -> None:
        """Ping every enabled servo and latch its present position.

        Refuses to start if a joint is resting outside its calibrated range --
        that means the hand was left in a state the endpoints do not describe,
        and the first command would drive it further. Override with
        `allow_start_outside_limits=True` only to jog it back by hand.
        """
        if self._opened:
            return
        if self.dry_run:
            # Seed each joint at its open endpoint: a plausible resting pose,
            # and one inside the calibrated range so the rest of the controller
            # behaves exactly as it would on hardware.
            for motor in self.motors:
                state = self.states[motor.name]
                state.present_position = motor.motor_open_position
                state.commanded_target = motor.motor_open_position
            if self.bus is not None:
                # A dry-run bus still records packets, which is the point of
                # using one -- so put the servos in position mode as usual.
                for motor in self.motors:
                    if motor.enabled:
                        self.bus.set_mode(motor.servo_id, MODE_SERVO)
                        if self.apply_runtime_tuning:
                            self.apply_tuning(motor)
            self._opened = True
            return

        assert self.bus is not None
        try:
            for motor in self.motors:
                if not motor.enabled:
                    continue
                if not self.bus.ping(motor.servo_id):
                    raise ControllerError(
                        f"{motor.name}: servo ID {motor.servo_id} ({motor.model}) did not "
                        "answer. Check wiring, power, and that the ID is right."
                    )
                position, speed = self.bus.read_pos_speed(motor.servo_id)
                state = self.states[motor.name]
                state.present_position = int(position)
                state.present_speed = int(speed)
                state.commanded_target = int(position)

                if not self.allow_start_outside_limits and not motor.limit.contains(int(position)):
                    raise ControllerError(
                        f"{motor.name}: resting at {position}, outside the calibrated "
                        f"range [{motor.limit.low}, {motor.limit.high}]. Jog it back "
                        "inside, or recalibrate if the range is wrong."
                    )

                self.bus.set_mode(motor.servo_id, MODE_SERVO)
                if self.apply_runtime_tuning:
                    self.apply_tuning(motor)
        except Exception:
            self.close()
            raise
        self._opened = True

    def apply_tuning(self, motor: MotorConfig) -> None:
        """Write this joint's torque limit and position PID to servo SRAM.

        SRAM, not EEPROM: these revert on power cycle, which is what you want
        while tuning. Persisting them is a deliberate separate act.
        """
        if self.bus is None:
            return
        if motor.torque_limit is not None:
            self.bus.set_torque_limit(motor.servo_id, motor.torque_limit)
        is_sts = getattr(self.bus, "is_sts", None)
        if motor.pid is not None and is_sts is not None and is_sts(motor.servo_id):
            # STS-family servos keep their PID in EEPROM (21-23), not at the HLS
            # SRAM addresses below; writing there would hit unrelated registers.
            return
        if motor.pid is not None:
            self.bus.write_byte(motor.servo_id, ADDR_POSITION_KP, motor.pid["kp"])
            self.bus.write_byte(motor.servo_id, ADDR_POSITION_KD, motor.pid["kd"])
            self.bus.write_byte(motor.servo_id, ADDR_POSITION_KI, motor.pid["ki"])

    # -- arming ----------------------------------------------------------

    def arm(self) -> None:
        """Enable torque and sync targets to where the joints actually are.

        Re-syncing matters: while disarmed the hand can be moved by hand, so a
        stale `commanded_target` would snap it back on the first tick.
        """
        if self.bus is not None:
            for motor in self.motors:
                if not motor.enabled:
                    continue
                if not self.dry_run:
                    position, speed = self.bus.read_pos_speed(motor.servo_id)
                    state = self.states[motor.name]
                    state.present_position = int(position)
                    state.present_speed = int(speed)
                    state.commanded_target = int(position)
                self.bus.enable_torque(motor.servo_id, True)
        self.armed = True

    def disarm(self) -> None:
        """Stop commanding. Torque is only released if configured to."""
        self.armed = False
        if self.bus is not None and self.disable_torque_on_disarm:
            for motor in self.motors:
                if motor.enabled:
                    self.bus.enable_torque(motor.servo_id, False)

    # -- commanding ------------------------------------------------------

    def set_joint_targets(self, targets: Mapping[str, float], *, now_s: float | None = None) -> None:
        """Set desired joint angles in radians. Unknown names are ignored.

        This only records intent -- nothing moves until `update()`.
        """
        now_s = time.monotonic() if now_s is None else now_s
        for name, joint_rad in targets.items():
            motor = self._by_name.get(name)
            if motor is None or not motor.enabled:
                continue
            state = self.states[name]
            try:
                state.desired_target = motor.joint_rad_to_counts(float(joint_rad))
            except ControllerError as exc:
                state.last_error = str(exc)
                continue
            state.last_input_stamp_s = now_s
            state.last_error = ""

    def set_motor_targets(self, targets: Mapping[str, int], *, now_s: float | None = None) -> None:
        """Set desired positions directly in servo counts, bypassing the angle
        mapping. Values are clamped to each joint's calibrated range."""
        now_s = time.monotonic() if now_s is None else now_s
        for name, counts in targets.items():
            motor = self._by_name.get(name)
            if motor is None or not motor.enabled:
                continue
            state = self.states[name]
            state.desired_target = motor.limit.clamp(int(counts))
            state.last_input_stamp_s = now_s
            state.last_error = ""

    def update(self, *, now_s: float | None = None) -> int:
        """Advance every joint one step toward its target. Returns commands sent.

        Does nothing while disarmed. Per joint, this skips the write when the
        remaining error is inside the deadband (so a held pose does not stream
        redundant traffic onto a shared bus) and otherwise moves at most
        `max_step_counts`.

        A servo that fails to answer is counted and recorded on that joint, not
        raised: one flaky servo must not stop the other four from being
        commanded. Watch `command_errors` and `last_error` for that.
        """
        if not self.armed:
            return 0
        now_s = time.monotonic() if now_s is None else now_s
        sent = 0

        for motor in self.motors:
            if not motor.enabled:
                continue
            state = self.states[motor.name]
            if state.desired_target is None:
                continue
            if self.input_timeout_s is not None:
                if state.last_input_stamp_s is None:
                    continue
                if now_s - state.last_input_stamp_s > self.input_timeout_s:
                    continue
            if state.commanded_target is None:
                state.commanded_target = state.desired_target

            error = state.desired_target - state.commanded_target
            if abs(error) <= motor.deadband_counts:
                continue
            step = int(clamp(error, -motor.max_step_counts, motor.max_step_counts))
            next_target = motor.limit.clamp(state.commanded_target + step)

            try:
                if self.bus is not None:
                    self.bus.write_position(
                        motor.servo_id,
                        next_target,
                        speed=motor.speed,
                        acc=motor.acc,
                        torque=motor.current_limit,
                        limit=motor.limit,
                    )
                state.commanded_target = next_target
                state.commands_sent += 1
                state.last_command_time_s = now_s
                state.last_error = ""
                sent += 1
            except (MotorBusError, ValueError) as exc:
                state.command_errors += 1
                state.last_error = f"command failed: {exc}"
        return sent

    # -- reading ---------------------------------------------------------

    def read_states(self) -> dict[str, MotorState]:
        """Refresh present position/speed for every enabled joint.

        A no-op in dry run, where the seeded positions are left as they are.
        """
        if self.bus is not None and not self.dry_run:
            for motor in self.motors:
                if not motor.enabled:
                    continue
                state = self.states[motor.name]
                try:
                    position, speed = self.bus.read_pos_speed(motor.servo_id)
                    state.present_position = int(position)
                    state.present_speed = int(speed)
                except MotorBusError as exc:
                    state.command_errors += 1
                    state.last_error = f"status read failed: {exc}"
        return self.states

    def joint_angles(self) -> dict[str, float]:
        """Present joint angles in radians, from the last known counts."""
        angles: dict[str, float] = {}
        for motor in self.motors:
            if not motor.enabled:
                continue
            position = self.states[motor.name].present_position
            angles[motor.name] = (
                0.0 if position is None else motor.counts_to_joint_rad(position)
            )
        return angles

    def diagnostics(self, *, now_s: float | None = None) -> list[dict[str, Any]]:
        """Per-joint health as plain dicts.

        Deliberately not a ROS DiagnosticArray -- a wrapper converts these, and
        a plain script can print them. `level` follows the usual convention:
        0 OK, 1 WARN, 2 ERROR.
        """
        now_s = time.monotonic() if now_s is None else now_s
        report: list[dict[str, Any]] = []
        for motor in self.motors:
            state = self.states[motor.name]
            input_age = (
                float("inf")
                if state.last_input_stamp_s is None
                else now_s - state.last_input_stamp_s
            )
            if not motor.enabled:
                level, message = 0, "disabled in config"
            elif state.last_error:
                level, message = 1, state.last_error
            elif state.last_input_stamp_s is None:
                level, message = 1, "waiting for a joint target"
            elif self.input_timeout_s is not None and input_age > self.input_timeout_s:
                level, message = 1, "joint target is stale; holding position"
            elif not self.armed:
                level, message = 1, "disarmed"
            elif self.dry_run:
                level, message = 0, "dry run"
            else:
                level, message = 0, "active"

            report.append(
                {
                    "name": motor.name,
                    "level": level,
                    "message": message,
                    "finger_id": motor.finger_id,
                    "servo_id": motor.servo_id,
                    "model": motor.model,
                    "enabled": motor.enabled,
                    "desired_target": state.desired_target,
                    "commanded_target": state.commanded_target,
                    "present_position": state.present_position,
                    "present_speed": state.present_speed,
                    "motor_open_position": motor.motor_open_position,
                    "motor_closed_position": motor.motor_closed_position,
                    "speed": motor.speed,
                    "acc": motor.acc,
                    "current_limit": motor.current_limit,
                    "torque_limit": motor.torque_limit,
                    "commands_sent": state.commands_sent,
                    "command_errors": state.command_errors,
                    "input_age_s": input_age,
                    "armed": self.armed,
                    "dry_run": self.dry_run,
                }
            )
        return report

    # -- teardown --------------------------------------------------------

    def close(self) -> None:
        """Release torque if configured to, then close the bus. Never raises."""
        if self.bus is None:
            return
        try:
            if self.disable_torque_on_shutdown:
                for motor in self.motors:
                    if motor.enabled:
                        try:
                            self.bus.enable_torque(motor.servo_id, False)
                        except MotorBusError:
                            pass
        finally:
            try:
                self.bus.close()
            except Exception:
                pass
            self.bus = None
            self.armed = False
            self._opened = False

    def __enter__(self) -> HandController:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
