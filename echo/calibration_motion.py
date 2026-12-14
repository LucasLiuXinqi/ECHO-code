"""Clearance positioning and holding for supervised hand calibration."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager

from echo.motorbus import MODE_SERVO, MotorBusError
from echo.motorconfig import MotorConfigError, find_motor, param, position_limit


def thumb_pose_for(joint: str) -> str | None:
    if joint.startswith("index"):
        return "CLOSED"
    if joint.startswith("ring"):
        return "OPEN"
    return None


def clearance_poses_for(joint: str) -> list[tuple[str, str]]:
    """Thumb first; main joint held open before calibrating its tip."""
    pose = thumb_pose_for(joint)
    poses = [("thumb", pose)] if pose else []
    if joint in ("index_tip", "ring_tip"):
        poses.append((joint.replace("_tip", "_main"), "OPEN"))
    return poses


@contextmanager
def _hold_motor_pose(bus, motor, pose, limit, *, speed, acc, torque, timeout_s, position_tolerance):
    sid = int(motor["servo_id"])
    name = str(motor["name"])
    if not bus.ping(sid):
        raise MotorBusError(f"{name} servo {sid} did not respond before clearance positioning")
    current = limit.open_position if bus.dry_run else bus.read_pos_speed(sid)[0]
    if not limit.low - position_tolerance <= current <= limit.high + position_tolerance:
        raise MotorConfigError(
            f"{name} rests at {current}, outside {limit.low}..{limit.high}; "
            "check its position/calibration before automatic clearance motion"
        )
    # Allow small measurement/holding error at an endpoint, but never command
    # outside the measured limits.
    current = limit.clamp(current)
    target = limit.closed_position if pose == "CLOSED" else limit.open_position

    def command(position):
        bus.write_position(sid, int(position), speed=speed, acc=acc, torque=torque, limit=limit)

    try:
        bus.set_mode(sid, MODE_SERVO)
        command(current)  # Replace any stale goal before enabling torque.
        bus.enable_torque(sid, True)
        # Let the servo's speed/acceleration profile perform the move. Waiting
        # on tiny intermediate goals can stall against friction with a P loop.
        command(target)
        deadline = time.monotonic() + timeout_s
        if not bus.dry_run:
            while True:
                measured, _ = bus.read_pos_speed(sid)
                if abs(measured - target) <= position_tolerance:
                    break
                if time.monotonic() >= deadline:
                    raise MotorBusError(
                        f"{name} failed to reach {pose} clearance: target {target}, "
                        f"read {measured}, tolerance {position_tolerance} counts"
                    )
                time.sleep(0.03)
        yield {"pose": pose, "servo_id": sid, "target": target}
    finally:
        bus.enable_torque(sid, False)


@contextmanager
def hold_thumb_for_joint(
    bus, cfg, joint: str, *, speed: int = 60, acc: int = 40,
    current_limit: int | None = None, timeout_s: float = 12.0,
    position_tolerance: int = 12,
):
    """Hold all clearance joints; retain the original API name for callers.

    Index: thumb CLOSED. Ring: thumb OPEN. Tips additionally require their
    main joint OPEN. All needed calibration is checked before any motion.
    current_limit overrides only the thumb; main joints use their own configs.
    The caller obtains operator readiness before entering this context.
    """
    poses = clearance_poses_for(joint)
    if not poses:
        yield None
        return
    if timeout_s <= 0 or position_tolerance < 0:
        raise ValueError("clearance timeout must be positive and tolerance nonnegative")
    selected = find_motor(cfg, name=joint)
    used_ids = {int(selected["servo_id"])}
    plans = []
    for name, pose in poses:
        motor = find_motor(cfg, name=name)
        try:
            limit = position_limit(motor)
        except MotorConfigError as exc:
            raise MotorConfigError(
                f"Calibrate and save BOTH {name} endpoints before calibrating {joint}."
            ) from exc
        sid = int(motor["servo_id"])
        if sid in used_ids:
            raise MotorConfigError("clearance and selected joints have the same servo ID")
        used_ids.add(sid)
        torque = int(
            current_limit if name == "thumb" and current_limit is not None
            else param(cfg, motor, "current_limit", 250)
        )
        if not 1 <= torque <= 32767:
            raise ValueError(f"{name} current limit must be in 1..32767 servo units")
        plans.append((motor, pose, limit, torque))
    with ExitStack() as stack:
        held = []
        for motor, pose, limit, torque in plans:
            held.append(stack.enter_context(_hold_motor_pose(
                bus, motor, pose, limit, speed=speed, acc=acc, torque=torque,
                timeout_s=timeout_s, position_tolerance=position_tolerance,
            )))
        yield {**held[0], "held_joints": held}
