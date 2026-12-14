"""Loading and querying the robot-side motor configuration.

Shared by stages 2 and 3. Parameter lookup falls back from the per-motor value
to the config's `defaults` block, so a joint that needs a different current
limit overrides only that field.

Stage 3 in particular must read endpoints from here rather than hardcoding
them: hardcoded values go stale the moment stage 2 is re-run, and commanding a
position outside the calibrated range drives the joint into a hard stop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from echo.config import CONFIG_DIR, load_yaml
from echo.motorbus import PositionLimit

#: Written by the user from motors.example.yaml; gitignored.
DEFAULT_MOTOR_CONFIG = CONFIG_DIR / "motors.yaml"


class MotorConfigError(RuntimeError):
    pass


def default_config_path() -> Path:
    return DEFAULT_MOTOR_CONFIG


def load_motor_config(path: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load the motor config, with a pointed error when it has not been created."""
    path = Path(path) if path is not None else DEFAULT_MOTOR_CONFIG
    if not path.exists():
        example = CONFIG_DIR / "motors.example.yaml"
        raise MotorConfigError(
            f"motor config not found: {path}\n"
            f"  Create it from the example and edit the serial port:\n"
            f"    cp {example} {path}"
        )
    cfg = load_yaml(path)
    if not isinstance(cfg.get("motors"), list):
        raise MotorConfigError(f"'motors' must be a list in {path}")
    return cfg, path


def motor_names(cfg: dict[str, Any]) -> list[str]:
    return [str(m["name"]) for m in cfg["motors"] if isinstance(m, dict) and "name" in m]


def find_motor(
    cfg: dict[str, Any], *, name: str | None = None, servo_id: int | None = None
) -> dict[str, Any]:
    """Find exactly one motor by name or servo ID."""
    if (name is None) == (servo_id is None):
        raise MotorConfigError("give exactly one of name or servo_id")

    matches = [
        motor
        for motor in cfg["motors"]
        if isinstance(motor, dict)
        and (
            motor.get("name") == name
            if name is not None
            else int(motor.get("servo_id", -1)) == servo_id
        )
    ]
    if len(matches) != 1:
        target = name if name is not None else f"servo_id={servo_id}"
        available = ", ".join(motor_names(cfg))
        raise MotorConfigError(
            f"expected one motor for {target}, found {len(matches)} (have: {available})"
        )
    return matches[0]


def param(cfg: dict[str, Any], motor: dict[str, Any], field: str, fallback: Any = None) -> Any:
    """Per-motor value, else the config default, else `fallback`."""
    if field in motor and motor[field] is not None:
        return motor[field]
    defaults = cfg.get("defaults", {}) or {}
    if field in defaults and defaults[field] is not None:
        return defaults[field]
    if fallback is None:
        raise MotorConfigError(
            f"'{field}' is not set for motor '{motor.get('name')}' and has no default"
        )
    return fallback


def position_limit(motor: dict[str, Any]) -> PositionLimit:
    """The joint's calibrated travel. Raises if stage 2 has not been run."""
    open_pos = motor.get("motor_open_position")
    closed_pos = motor.get("motor_closed_position")
    if open_pos is None or closed_pos is None:
        raise MotorConfigError(
            f"motor '{motor.get('name')}' has no calibrated endpoints; "
            "run calibrate_motors.py first"
        )
    if int(open_pos) == int(closed_pos):
        raise MotorConfigError(
            f"motor '{motor.get('name')}' has identical open and closed positions; recalibrate"
        )
    return PositionLimit(open_position=int(open_pos), closed_position=int(closed_pos))


def resolve_port(cfg: dict[str, Any], override: str | None = None) -> str:
    port = override or (cfg.get("serial", {}) or {}).get("port")
    if not port:
        raise MotorConfigError("no serial port in config and none given with --port")
    if "XXXXXXXXXX" in str(port):
        raise MotorConfigError(
            f"serial port is still the example placeholder: {port}\n"
            "  Set the real path. Find it with:\n"
            "    ls -l /dev/serial/by-id/     (Linux)\n"
            "    ls /dev/cu.usb*              (macOS)"
        )
    return str(port)


def resolve_baud(cfg: dict[str, Any], override: int | None = None) -> int:
    return int(override or (cfg.get("serial", {}) or {}).get("baud", 1_000_000))
