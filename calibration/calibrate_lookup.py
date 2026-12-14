#!/usr/bin/env python3
"""Stage 3 - build motor-to-encoder lookup tables.

Sweeps each motor across its calibrated range while reading the robot-side
encoder, producing the mapping that teleoperation actually uses: normalized
encoder travel `q` against settled normalized motor position `p_read`.

Tables are direction-specific. The linkages have free play -- with the motor
held, the joint can sit anywhere inside a small dead zone, and where it rests
depends on which way it arrived -- so closing and opening passes are recorded
and stored separately. Collapsing them into one curve bakes the play into a
tracking error you cannot correct later.

A third pass, `loaded`, measures where the joint sits when an external load
pushes the finger toward OPEN, which is what a grasped object does. Run it with
a rubber band pulling the fingertip open (`--passes loaded`), or push by hand at
each point (`--passes loaded --loaded-prompt`, which waits for Enter before each
capture). It writes to its own folder so the no-load tables are kept.

Endpoints come from the motor config, never from a flag. Hardcoded endpoints go
stale the moment stage 2 is re-run, and commanding a position outside the
calibrated range drives the joint into a hard stop.

There is typically one robot-side encoder, physically moved between joints, so
each joint pauses for you to remount it and re-checks the magnet before any
motion.

Examples:
    ./calibrate_lookup.py --joints index_tip --encoder-bus 10
    ./calibrate_lookup.py --joints all --encoder-bus 10
    ./calibrate_lookup.py --joints index_main --encoder-bus 8 --passes loaded
                          --loaded-prompt --current-limit 800 --repeats 2
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.as5600 import (  # noqa: E402
    DEFAULT_ADDRESS,
    STATUS_MD,
    StreamReader,
    check_adb,
    raw_to_angle_deg,
    require_healthy_magnet,
    shortest_delta_counts,
    status_text,
)
from echo.config import OUTPUT_DIR, write_yaml  # noqa: E402
from echo.calibration_motion import clearance_poses_for, hold_thumb_for_joint, thumb_pose_for  # noqa: E402
from echo.motorbus import MODE_SERVO, HLSBus, MotorBusError  # noqa: E402
from echo.motorconfig import (  # noqa: E402
    MotorConfigError,
    find_motor,
    load_motor_config,
    motor_names,
    param,
    position_limit,
    resolve_baud,
    resolve_port,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def median_int(values: list[int]) -> int:
    return int(round(statistics.median(values)))


def median_optional(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return median_int(present) if present else None


def unwrap_from_open(raw: int, open_raw: int) -> int:
    """Express `raw` on a continuous axis anchored at the open endpoint."""
    return open_raw + shortest_delta_counts(raw, open_raw)


def normalize(value: float, open_value: float, close_value: float) -> float:
    span = close_value - open_value
    if span == 0:
        raise RuntimeError("cannot normalize with identical open/close values")
    return (value - open_value) / span


@dataclass
class Observation:
    index: int
    repeat: int
    direction: str
    p_cmd: float
    motor_cmd: int
    motor_read: int
    encoder_raw: int
    encoder_unwrapped: int
    p_read: float
    q: float
    temperature_c: int | None
    current_ma: int | None
    load: int | None
    voltage_v: float | None
    timestamp: str
    encoder_status: int
    motor_error: int
    valid: bool
    reject_reason: str

    def to_row(self) -> list[Any]:
        return [
            self.index,
            self.repeat,
            self.direction,
            f"{self.p_cmd:.6f}",
            self.motor_cmd,
            self.motor_read,
            self.encoder_raw,
            self.encoder_unwrapped,
            f"{self.p_read:.6f}",
            f"{self.q:.6f}",
            "" if self.temperature_c is None else self.temperature_c,
            "" if self.current_ma is None else self.current_ma,
            "" if self.load is None else self.load,
            "" if self.voltage_v is None else f"{self.voltage_v:.3f}",
            self.timestamp,
            f"0x{self.encoder_status:02x}",
            status_text(self.encoder_status),
            self.motor_error,
            int(self.valid),
            self.reject_reason,
        ]


OBSERVATION_COLUMNS = [
    "index",
    "repeat",
    "direction",
    "p_cmd",
    "motor_cmd",
    "motor_read",
    "encoder_raw",
    "encoder_unwrapped",
    "p_read",
    "q",
    "temperature_c",
    "current_ma",
    "load",
    "voltage_v",
    "timestamp",
    "encoder_status",
    "encoder_status_text",
    "motor_error",
    "valid",
    "reject_reason",
]


#: Pass labels and the order the sweep points are visited in. `loaded` visits
#: them open-to-closed like `closing`, because the load (hand or band) pushes
#: the finger open, which is the side of the play a grasp settles on.
PASS_ORDERS = {
    "closing": "forward",
    "opening": "reverse",
    "loaded": "forward",         # finger pushed toward OPEN (a grasped object)
    "loaded_closed": "forward",  # finger pushed toward CLOSED (the other side of the play)
}
LOADED_PASSES = ("loaded", "loaded_closed")
PUSH_DIRECTION = {"loaded": "OPEN", "loaded_closed": "CLOSED"}
DEFAULT_PASSES = ("closing", "opening")


@dataclass
class SweepSettings:
    speed: int
    acc: int
    current_limit: int
    num_points: int
    repeats: int
    settle_s: float
    sample_window_s: float
    position_tolerance: int
    move_timeout_s: float
    motor_error_tolerance: int
    max_temperature_c: int
    ignore_magnet_status: bool = False
    encoder_address: int = DEFAULT_ADDRESS
    passes: tuple[str, ...] = DEFAULT_PASSES
    #: Wait for Enter at every `loaded` point so the operator can push the
    #: fingertip toward open and hold it through the capture window.
    loaded_prompt: bool = False
    #: Appended to the output folder name: `<joint>_lookup_<suffix>`.
    output_suffix: str = ""
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------


def command_and_wait(bus: HLSBus, servo_id: int, target: int, s: SweepSettings, limit) -> None:
    """Command a position and block until it is reached and settled."""
    bus.write_position(
        servo_id, target, speed=s.speed, acc=s.acc, torque=s.current_limit, limit=limit
    )
    deadline = time.monotonic() + s.move_timeout_s
    reached_at: float | None = None
    last_pos: int | None = None
    while True:
        now = time.monotonic()
        try:
            last_pos, _speed = bus.read_pos_speed(servo_id)
        except MotorBusError as exc:
            print(f"    status read warning: {exc}")
            last_pos = None
        if last_pos is not None and abs(last_pos - target) <= s.position_tolerance:
            if reached_at is None:
                reached_at = now
            if now - reached_at >= s.settle_s:
                return
        else:
            reached_at = None
        if now >= deadline:
            raise RuntimeError(
                f"timeout reaching target {target} (last position {last_pos}). "
                "The joint may be binding, or current_limit is too low to move it."
            )
        time.sleep(0.04)


def capture_settled(
    bus: HLSBus,
    servo_id: int,
    reader: StreamReader,
    *,
    index: int,
    repeat: int,
    direction: str,
    p_cmd: float,
    motor_cmd: int,
    refs: dict[str, int],
    s: SweepSettings,
) -> Observation:
    """Sample motor and encoder while the joint is held still, then reduce to medians."""
    start = time.monotonic()
    positions: list[int] = []
    temps: list[int | None] = []
    currents: list[int | None] = []
    loads: list[int | None] = []
    voltages: list[float] = []

    while time.monotonic() - start < s.sample_window_s:
        try:
            fb = bus.feedback(servo_id)
            positions.append(fb.position)
            temps.append(fb.temperature_c)
            currents.append(fb.current_ma)
            loads.append(fb.load)
            voltages.append(fb.voltage_v)
        except MotorBusError:
            # A dropped reply mid-window is tolerable; an empty window is not.
            pass
        time.sleep(0.03)

    samples = [smp for smp in reader.recent(10_000) if smp.monotonic_s >= start]
    if not positions:
        raise RuntimeError("no motor position samples during settled capture")
    if not samples:
        raise RuntimeError(
            f"no encoder samples during settled capture; errors={reader.last_errors()}"
        )

    encoder_raw = median_int([smp.raw for smp in samples])
    encoder_status = median_int([smp.status for smp in samples])
    encoder_unwrapped = unwrap_from_open(encoder_raw, refs["encoder_open_raw"])
    motor_read = median_int(positions)
    p_read = normalize(motor_read, refs["motor_open_read"], refs["motor_close_read"])
    q = normalize(
        encoder_unwrapped, refs["encoder_open_unwrapped"], refs["encoder_close_unwrapped"]
    )
    temperature = median_optional(temps)
    motor_error = motor_read - motor_cmd

    rejects: list[str] = []
    if abs(motor_error) > s.motor_error_tolerance:
        rejects.append(f"motor_error>{s.motor_error_tolerance}")
    if not s.ignore_magnet_status and not encoder_status & STATUS_MD:
        rejects.append("encoder_no_magnet")
    if temperature is not None and temperature >= s.max_temperature_c:
        rejects.append(f"temperature>={s.max_temperature_c}")
    if not -0.05 <= p_read <= 1.05:
        rejects.append("p_read_out_of_range")
    if not -0.10 <= q <= 1.10:
        rejects.append("q_out_of_range")

    return Observation(
        index=index,
        repeat=repeat,
        direction=direction,
        p_cmd=p_cmd,
        motor_cmd=motor_cmd,
        motor_read=motor_read,
        encoder_raw=encoder_raw,
        encoder_unwrapped=encoder_unwrapped,
        p_read=p_read,
        q=q,
        temperature_c=temperature,
        current_ma=median_optional(currents),
        load=median_optional(loads),
        voltage_v=statistics.median(voltages) if voltages else None,
        timestamp=utc_now(),
        encoder_status=encoder_status,
        motor_error=motor_error,
        valid=not rejects,
        reject_reason=";".join(rejects),
    )


def measure_endpoint(
    bus: HLSBus, servo_id: int, reader: StreamReader, target: int, s: SweepSettings, limit
) -> tuple[int, int]:
    """Drive to an endpoint and return (motor_read, encoder_raw) medians."""
    command_and_wait(bus, servo_id, target, s, limit)
    start = time.monotonic()
    positions: list[int] = []
    while time.monotonic() - start < s.sample_window_s:
        try:
            positions.append(bus.read_pos_speed(servo_id)[0])
        except MotorBusError:
            pass
        time.sleep(0.03)
    samples = [smp for smp in reader.recent(10_000) if smp.monotonic_s >= start]
    if not positions or not samples:
        raise RuntimeError(f"failed to capture endpoint at {target}")
    return median_int(positions), median_int([smp.raw for smp in samples])


# --------------------------------------------------------------------------
# Table reduction
# --------------------------------------------------------------------------


def median_table(observations: list[Observation], direction: str, num_points: int):
    """Reduce repeats to one median row per sweep point, sorted by q."""
    table: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index in range(num_points):
        group = [
            o for o in observations if o.direction == direction and o.index == index and o.valid
        ]
        if not group:
            warnings.append(f"{direction} index {index}: no valid observations")
            continue
        table.append(
            {
                "direction": direction,
                "index": index,
                "q": float(statistics.median([o.q for o in group])),
                "p_read": float(statistics.median([o.p_read for o in group])),
                "p_cmd": float(statistics.median([o.p_cmd for o in group])),
                "motor_read": float(statistics.median([o.motor_read for o in group])),
                "samples": len(group),
            }
        )

    ordered = sorted(table, key=lambda row: row["q"])
    # q must increase monotonically for interpolation to be well defined.
    for prev, curr in zip(ordered, ordered[1:]):
        if curr["q"] <= prev["q"]:
            warnings.append(
                f"{direction}: non-monotonic q between indices {prev['index']}->{curr['index']}"
            )
    return ordered, warnings


def analyze(
    observations: list[Observation], passes: tuple[str, ...] = DEFAULT_PASSES
) -> dict[str, Any]:
    valid = [o for o in observations if o.valid]
    invalid = [o for o in observations if not o.valid]
    reasons: dict[str, int] = {}
    for obs in invalid:
        reasons[obs.reject_reason] = reasons.get(obs.reject_reason, 0) + 1

    directions: dict[str, Any] = {}
    for direction in passes:
        rows = [o for o in valid if o.direction == direction]
        if not rows:
            directions[direction] = {"valid": 0}
            continue
        q_values = [o.q for o in rows]
        p_values = [o.p_read for o in rows]
        entry = {
            "valid": len(rows),
            "q_min": min(q_values),
            "q_max": max(q_values),
            "p_read_min": min(p_values),
            "p_read_max": max(p_values),
            "motor_error_min": min(o.motor_error for o in rows),
            "motor_error_max": max(o.motor_error for o in rows),
        }
        if len(rows) > 2 and len(set(q_values)) > 1 and len(set(p_values)) > 1:
            entry["correlation"] = statistics.correlation(p_values, q_values)
        directions[direction] = entry

    return {
        "total_observations": len(observations),
        "valid_observations": len(valid),
        "invalid_observations": len(invalid),
        "invalid_reasons": reasons,
        "directions": directions,
    }


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Per-joint sweep
# --------------------------------------------------------------------------


def sweep_joint(
    bus: HLSBus, motor: dict[str, Any], encoder_bus: int, s: SweepSettings, adb_path: str
) -> tuple[list[Observation], dict[str, Any]]:
    servo_id = int(motor["servo_id"])
    limit = position_limit(motor)
    open_cmd = limit.open_position
    close_cmd = limit.closed_position

    reader = StreamReader(
        adb_path=adb_path,
        bus=encoder_bus,
        address=s.encoder_address,
        period_s=0.02,
        history_size=20_000,
    )
    reader.start()
    observations: list[Observation] = []
    try:
        reader.wait_for_stream(timeout_s=5.0)
        bus.set_mode(servo_id, MODE_SERVO)
        bus.enable_torque(servo_id, True)
        try:
            print("  measuring endpoints...")
            motor_open_read, encoder_open_raw = measure_endpoint(
                bus, servo_id, reader, open_cmd, s, limit
            )
            motor_close_read, encoder_close_raw = measure_endpoint(
                bus, servo_id, reader, close_cmd, s, limit
            )
            encoder_close_unwrapped = unwrap_from_open(encoder_close_raw, encoder_open_raw)

            if motor_close_read == motor_open_read:
                raise RuntimeError("motor open/close reads are identical")
            if encoder_close_unwrapped == encoder_open_raw:
                raise RuntimeError(
                    "encoder open/close reads are identical -- is the encoder on the "
                    "joint being swept?"
                )

            print(
                f"    open:  motor={motor_open_read} encoder={encoder_open_raw} "
                f"({raw_to_angle_deg(encoder_open_raw):.2f} deg)"
            )
            print(
                f"    close: motor={motor_close_read} encoder={encoder_close_raw} "
                f"({raw_to_angle_deg(encoder_close_raw):.2f} deg)"
            )

            refs = {
                "encoder_open_raw": encoder_open_raw,
                "motor_open_read": motor_open_read,
                "motor_close_read": motor_close_read,
                "encoder_open_unwrapped": encoder_open_raw,
                "encoder_close_unwrapped": encoder_close_unwrapped,
            }
            endpoints = {
                "motor_open_command": open_cmd,
                "motor_close_command": close_cmd,
                "motor_open_read": motor_open_read,
                "motor_close_read": motor_close_read,
                "encoder_open_raw": encoder_open_raw,
                "encoder_close_raw": encoder_close_raw,
                "encoder_close_unwrapped": encoder_close_unwrapped,
                "encoder_open_angle_deg": raw_to_angle_deg(encoder_open_raw),
                "encoder_close_angle_deg": raw_to_angle_deg(encoder_close_raw),
            }

            p_values = [i / (s.num_points - 1) for i in range(s.num_points)]
            for repeat in range(s.repeats):
                for direction in s.passes:
                    print(f"  repeat {repeat + 1}/{s.repeats}: {direction} pass")
                    sequence = (
                        list(enumerate(p_values))
                        if PASS_ORDERS[direction] == "forward"
                        else [
                            (s.num_points - 1 - i, p)
                            for i, p in enumerate(reversed(p_values))
                        ]
                    )
                    if direction in LOADED_PASSES and not s.loaded_prompt:
                        print("    (loaded pass without prompt: the band must already be on)")
                    for index, p_cmd in sequence:
                        motor_cmd = int(round(open_cmd + p_cmd * (close_cmd - open_cmd)))
                        command_and_wait(bus, servo_id, motor_cmd, s, limit)
                        if direction in LOADED_PASSES and s.loaded_prompt:
                            input(
                                f"    idx={index:02d} p={p_cmd:.3f}: push the fingertip "
                                f"toward {PUSH_DIRECTION[direction]}, keep holding, press Enter..."
                            )
                        obs = capture_settled(
                            bus,
                            servo_id,
                            reader,
                            index=index,
                            repeat=repeat,
                            direction=direction,
                            p_cmd=p_cmd,
                            motor_cmd=motor_cmd,
                            refs=refs,
                            s=s,
                        )
                        observations.append(obs)
                        flag = "" if obs.valid else f"  REJECT {obs.reject_reason}"
                        load_note = (
                            f" current={obs.current_ma}mA err={obs.motor_error:+d}"
                            if direction in LOADED_PASSES
                            else ""
                        )
                        print(
                            f"    {direction[:5]} idx={index:02d} p={p_cmd:.3f} "
                            f"q={obs.q:+.3f} p_read={obs.p_read:+.3f}{load_note}{flag}"
                        )
                        if direction in LOADED_PASSES and s.loaded_prompt:
                            print("      captured; release the finger")
        finally:
            try:
                bus.enable_torque(servo_id, False)
            except MotorBusError:
                pass
    finally:
        reader.close()

    return observations, endpoints


def write_joint_results(
    joint: str, observations: list[Observation], endpoints: dict[str, Any], s: SweepSettings, motor
) -> tuple[Path, list[str]]:
    suffix = f"_{s.output_suffix}" if s.output_suffix else ""
    out_dir = OUTPUT_DIR / f"{joint}_lookup{suffix}"
    obs_path = out_dir / f"{joint}_observations.csv"
    lookup_path = out_dir / f"{joint}_lookup_table.csv"
    meta_path = out_dir / f"{joint}_metadata.yaml"

    write_csv(obs_path, OBSERVATION_COLUMNS, [o.to_row() for o in observations])

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for direction in s.passes:
        table, table_warnings = median_table(observations, direction, s.num_points)
        rows.extend(table)
        warnings.extend(table_warnings)
    write_csv(
        lookup_path,
        ["direction", "q", "p_read", "p_cmd", "index", "samples"],
        [
            [r["direction"], f"{r['q']:.6f}", f"{r['p_read']:.6f}", f"{r['p_cmd']:.6f}",
             r["index"], r["samples"]]
            for r in rows
        ],
    )

    quality = analyze(observations, s.passes)
    write_yaml(
        meta_path,
        {
            "created_utc": utc_now(),
            "joint": joint,
            "motor": {
                "servo_id": motor.get("servo_id"),
                "model": motor.get("model"),
            },
            "sweep": {
                "num_points": s.num_points,
                "repeats": s.repeats,
                "speed": s.speed,
                "acc": s.acc,
                "current_limit": s.current_limit,
                "settle_s": s.settle_s,
                "sample_window_s": s.sample_window_s,
                "position_tolerance": s.position_tolerance,
                "motor_error_tolerance": s.motor_error_tolerance,
                "passes": list(s.passes),
                "loaded_prompt": s.loaded_prompt,
            },
            "endpoints": endpoints,
            "quality": quality,
            "warnings": warnings,
            "files": {
                "observations_csv": str(obs_path),
                "lookup_csv": str(lookup_path),
            },
        },
    )
    return out_dir, warnings


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--joints", default="all", help="Comma-separated joints, or 'all'")
    parser.add_argument(
        "--encoder-bus",
        type=int,
        required=True,
        help=(
            "I2C bus of the ROBOT-SIDE encoder. Must be stated explicitly -- the "
            "glove encoders occupy their own buses, and sweeping against one of "
            "those silently produces an invalid table."
        ),
    )
    parser.add_argument("--encoder-address", type=lambda t: int(t, 0), default=DEFAULT_ADDRESS)
    parser.add_argument("--adb-path", default="adb")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baud", type=int, default=None)
    parser.add_argument("--num-points", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--speed", type=int, default=60)
    parser.add_argument("--acc", type=int, default=40)
    parser.add_argument(
        "--current-limit",
        type=int,
        default=None,
        help="Override; by default each joint's configured current_limit is used.",
    )
    parser.add_argument(
        "--thumb-current-limit", type=int, default=None,
        help="Thumb clearance current cap only; defaults to the thumb's configured current_limit",
    )
    parser.add_argument(
        "--settle-s",
        type=float,
        default=1.5,
        help=(
            "Settle time at each point. The endpoint phase makes one large jump; "
            "too short and the tendon has not caught up, which mis-measures the "
            "encoder span and rejects most of the sweep as q_out_of_range."
        ),
    )
    parser.add_argument("--sample-window-s", type=float, default=0.4)
    parser.add_argument("--position-tolerance", type=int, default=12)
    parser.add_argument("--move-timeout-s", type=float, default=12.0)
    parser.add_argument("--motor-error-tolerance", type=int, default=60)
    parser.add_argument("--max-temperature-c", type=int, default=65)
    parser.add_argument("--ignore-magnet-status", action="store_true")
    parser.add_argument(
        "--passes",
        default=",".join(DEFAULT_PASSES),
        help=(
            "Comma-separated passes per repeat, from: closing, opening, loaded, "
            "loaded_closed. 'loaded' sweeps open-to-closed with an external load "
            "pushing the finger OPEN, as a grasped object does; 'loaded_closed' "
            "pushes it CLOSED, the other side of the play."
        ),
    )
    parser.add_argument(
        "--loaded-prompt",
        action="store_true",
        help="At each 'loaded' point, wait for Enter so the operator can push and hold the finger",
    )
    parser.add_argument(
        "--output-suffix",
        default=None,
        help=(
            "Write to output/<joint>_lookup_<suffix>/ instead of the folder teleop reads. "
            "Defaults to 'loaded' whenever the passes include 'loaded', so a loaded "
            "sweep never overwrites the no-load tables."
        ),
    )
    parser.add_argument("--yes", action="store_true", help="Skip the per-joint prompt")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    try:
        check_adb(args.adb_path)
        cfg, config_path = load_motor_config(args.config)
        available = motor_names(cfg)
        joints = (
            available
            if args.joints == "all"
            else [j.strip() for j in args.joints.split(",") if j.strip()]
        )
        unknown = [j for j in joints if j not in available]
        if unknown:
            raise MotorConfigError(
                f"unknown joint(s): {', '.join(unknown)} (have: {', '.join(available)})"
            )
        port = resolve_port(cfg, args.port)
        baud = resolve_baud(cfg, args.baud)
        passes = tuple(p.strip() for p in args.passes.split(",") if p.strip())
        bad = [p for p in passes if p not in PASS_ORDERS]
        if not passes or bad or len(set(passes)) != len(passes):
            raise RuntimeError(
                f"--passes must be distinct names from {', '.join(PASS_ORDERS)}; got {args.passes!r}"
            )
        if args.loaded_prompt and not set(passes) & set(LOADED_PASSES):
            raise RuntimeError("--loaded-prompt needs a 'loaded' or 'loaded_closed' pass")
        output_suffix = args.output_suffix
        if output_suffix is None:
            output_suffix = "loaded" if set(passes) & set(LOADED_PASSES) else ""
    except (MotorConfigError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Sweeping {len(joints)} joint(s): {', '.join(joints)}")
    print(f"  config:      {config_path}")
    print(f"  motor port:  {port}")
    print(f"  encoder bus: {args.encoder_bus}")
    print(f"  passes:      {', '.join(passes)}"
          + (" (prompt at each loaded point)" if args.loaded_prompt else ""))
    if output_suffix:
        print(f"  output:      <joint>_lookup_{output_suffix}/ (no-load tables untouched)")

    failed: list[str] = []
    with HLSBus(port, baud) as bus:
        for joint in joints:
            motor = find_motor(cfg, name=joint)
            settings = SweepSettings(
                speed=args.speed,
                acc=args.acc,
                current_limit=int(
                    args.current_limit or param(cfg, motor, "current_limit", 200)
                ),
                num_points=args.num_points,
                repeats=args.repeats,
                settle_s=args.settle_s,
                sample_window_s=args.sample_window_s,
                position_tolerance=args.position_tolerance,
                move_timeout_s=args.move_timeout_s,
                motor_error_tolerance=args.motor_error_tolerance,
                max_temperature_c=args.max_temperature_c,
                ignore_magnet_status=args.ignore_magnet_status,
                encoder_address=args.encoder_address,
                passes=passes,
                loaded_prompt=args.loaded_prompt,
                output_suffix=output_suffix,
            )

            print(f"\n{'=' * 60}\n {joint}  (servo {motor['servo_id']}, "
                  f"encoder bus {args.encoder_bus})\n{'=' * 60}")
            print(f">>> Mount the robot-side encoder on '{joint}'")
            pose = thumb_pose_for(joint)
            if pose:
                description = ", ".join(f"{n} {p}" for n, p in clearance_poses_for(joint))
                print(f">>> Clearance joints will be positioned and held: {description}")
            if not args.yes:
                answer = input("Press Enter when ready (or 's' to skip): ").strip().lower()
                if answer == "s":
                    print(f"  skipped {joint}")
                    continue

            try:
                require_healthy_magnet(args.adb_path, args.encoder_bus, args.encoder_address)
                print(f"  encoder bus {args.encoder_bus} magnet OK")
                with hold_thumb_for_joint(
                    bus, cfg, joint, speed=args.speed, acc=args.acc,
                    current_limit=args.thumb_current_limit,
                ):
                    observations, endpoints = sweep_joint(
                        bus, motor, args.encoder_bus, settings, args.adb_path
                    )
                out_dir, warnings = write_joint_results(
                    joint, observations, endpoints, settings, motor
                )
                valid = sum(1 for o in observations if o.valid)
                print(f"  wrote {out_dir}  ({valid}/{len(observations)} valid)")
                if warnings:
                    failed.append(joint)
                    for warning in warnings:
                        print(f"  WARNING: {warning}")
            except (MotorBusError, MotorConfigError, RuntimeError) as exc:
                print(f"  ERROR sweeping {joint}: {exc}", file=sys.stderr)
                failed.append(joint)

    print(f"\nLookup tables written under {OUTPUT_DIR}")
    if failed:
        print(f"Joints with warnings or errors: {', '.join(failed)}")
        print("  Check <joint>_lookup*/<joint>_metadata.yaml for details.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
