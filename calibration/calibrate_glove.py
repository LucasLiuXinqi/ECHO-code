#!/usr/bin/env python3
"""Stage 1 - capture glove encoder endpoints (raw open/closed counts per joint).

For each joint you move the glove to OPEN and to CLOSED; the script records a
trimmed average of the raw AS5600 counts plus magnet diagnostics. The result
feeds every later stage, so a bad capture here propagates everywhere.

Two ways to associate joints with I2C buses:

  auto (default)  Waggle one joint at a time; whichever encoder moves is that
                  joint. Buses are consumed as they are assigned.
  manual          --mapping thumb:5,index_tip:6,...

Calibrating a subset merges into the existing file rather than replacing it, so
recalibrating one joint leaves the other four intact. The previous file is
backed up alongside itself first.

Examples:
    ./calibrate_glove.py                                # all five joints
    ./calibrate_glove.py --joints index_tip --buses 7   # just one
    ./calibrate_glove.py --mapping thumb:5,index_tip:6  # skip auto-detection
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Allow running this file directly from a clone, without installing anything.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from echo.as5600 import (  # noqa: E402
    COUNTS_PER_REV,
    DEFAULT_ADDRESS,
    CaptureResult,
    StreamReader,
    check_adb,
    magnet_healthy,
    probe,
    counts_to_angle_rad,
    shortest_delta_counts,
    unwrapped_range_counts,
)
from echo.config import (  # noqa: E402
    default_encoder_endpoints_path,
    load_yaml,
    write_yaml,
)
from echo.tui import (  # noqa: E402
    live_prompt,
    read_prompt,
    render_motion_readers,
    render_reader,
    show_live_for_duration,
)

DEFAULT_JOINTS = "thumb,index_tip,index_main,ring_tip,ring_main"
DEFAULT_BUSES = "5,6,7,8,9,10,11,12"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------


def parse_mapping(text: str) -> list[tuple[str, int]]:
    result: list[tuple[str, int]] = []
    seen_names: set[str] = set()
    seen_buses: set[int] = set()
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise argparse.ArgumentTypeError(
                "mapping entries must look like joint_name:i2c_bus"
            )
        name, bus_text = item.split(":", 1)
        name = name.strip()
        try:
            bus = int(bus_text.strip(), 0)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid bus in mapping entry {item!r}") from exc
        if not name:
            raise argparse.ArgumentTypeError("joint name cannot be empty")
        if name in seen_names:
            raise argparse.ArgumentTypeError(f"duplicate joint name in mapping: {name}")
        if bus in seen_buses:
            raise argparse.ArgumentTypeError(f"duplicate i2c bus in mapping: {bus}")
        seen_names.add(name)
        seen_buses.add(bus)
        result.append((name, bus))
    if not result:
        raise argparse.ArgumentTypeError("mapping cannot be empty")
    return result


def parse_name_list(text: str) -> list[str]:
    names = [item.strip() for item in text.split(",") if item.strip()]
    if not names:
        raise argparse.ArgumentTypeError("joint list cannot be empty")
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError("joint list contains duplicate names")
    return names


def parse_bus_list(text: str) -> list[int]:
    buses: list[int] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            buses.append(int(item, 0))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid i2c bus: {item!r}") from exc
    if not buses:
        raise argparse.ArgumentTypeError("bus list cannot be empty")
    if len(set(buses)) != len(buses):
        raise argparse.ArgumentTypeError("bus list contains duplicate buses")
    return buses


# --------------------------------------------------------------------------
# Bus discovery
# --------------------------------------------------------------------------


def discover_encoder_buses(adb_path: str, buses: list[int], address: int) -> list[int]:
    """Probe candidate mux channels without assuming where cables were plugged."""
    found = []
    for bus in buses:
        try:
            sample = probe(adb_path, bus, address, timeout_s=1.0)
        except RuntimeError as exc:
            print(f"  i2c-{bus}: unavailable ({exc})")
            continue
        print(f"  i2c-{bus}: responding, status=0x{sample.status:02x}")
        if not magnet_healthy(sample.status):
            raise RuntimeError(f"i2c-{bus}: fix encoder magnet/airgap before mapping")
        found.append(bus)
    return found


def detect_moving_bus(**kwargs) -> int:
    """Retry uncertain motion detection without losing earlier calibration."""
    while True:
        try:
            return _detect_moving_bus_once(**kwargs)
        except RuntimeError as exc:
            print(f"Detection failed: {exc}")
            answer = read_prompt("Enter: retry this joint; q: quit: ")
            if answer == "q":
                raise KeyboardInterrupt


def _detect_moving_bus_once(
    adb_path: str,
    buses: list[int],
    address: int,
    period_s: float,
    joint_name: str,
    detect_s: float,
    threshold_counts: int,
    live: bool,
    live_interval_s: float,
) -> int:
    """Identify which bus carries `joint_name` by watching for movement."""
    if not buses:
        raise RuntimeError("no unassigned encoder buses remain")

    print(f"\nMove {joint_name} only. Keep moving it for {detect_s:.1f}s.")
    read_prompt("Press Enter when you are ready to start motion detection: ")

    readers = {
        bus: StreamReader(
            adb_path=adb_path,
            bus=bus,
            address=address,
            period_s=period_s,
            history_size=max(200, int(detect_s / max(period_s, 0.001)) + 20),
        )
        for bus in buses
    }
    try:
        for reader in readers.values():
            reader.start()
        for reader in readers.values():
            reader.wait_for_stream(timeout_s=5.0)
            reader.clear()
        print("Detecting movement now...")
        show_live_for_duration(
            "motion detect",
            detect_s,
            lambda: render_motion_readers(readers),
            interval_s=live_interval_s,
            enabled=live,
        )

        scores: list[tuple[int, int, int, int]] = []
        for bus, reader in readers.items():
            samples = reader.recent(10_000)
            if len(samples) < 3 or any(not magnet_healthy(s.status) for s in samples):
                raise RuntimeError(f"i2c-{bus}: insufficient samples or unhealthy magnet")
            score = unwrapped_range_counts(samples)
            last_status = samples[-1].status if samples else 0xFF
            scores.append((score, bus, len(samples), last_status))
        scores.sort(reverse=True)
    finally:
        for reader in readers.values():
            reader.close()

    print("Motion scores:")
    for score, bus, count, status in scores:
        print(f"  i2c-{bus}: movement={score} counts samples={count} status=0x{status:02x}")

    best_score, best_bus, _count, _status = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0
    # Require the winner to clear the threshold AND to beat the runner-up
    # decisively; mechanical coupling between fingers moves neighbours a little.
    confident = best_score >= threshold_counts and (
        second_score == 0 or best_score >= max(threshold_counts, second_score * 2)
    )
    if confident:
        print(f"Detected {joint_name} on /dev/i2c-{best_bus}.")
        return best_bus

    while True:
        answer = read_prompt(
            f"Detection was ambiguous. Use /dev/i2c-{best_bus} for {joint_name}? "
            "[y/N or bus number]: "
        )
        if answer == "y":
            return best_bus
        if answer in {"", "n", "no"}:
            raise RuntimeError(
                f"ambiguous motion detection for {joint_name}; move only that joint and retry"
            )
        try:
            chosen = int(answer, 0)
        except ValueError:
            print("Enter y, n, or an i2c bus number.")
            continue
        if chosen not in buses:
            print(f"Bus {chosen} is not in the remaining candidate set: {buses}")
            continue
        return chosen


# --------------------------------------------------------------------------
# Capture
# --------------------------------------------------------------------------


def capture_pose(
    reader: StreamReader,
    joint_name: str,
    pose: str,
    sample_count: int,
    settle_s: float,
    live: bool,
    live_interval_s: float,
) -> CaptureResult | None:
    """Hold a pose, settle, then average a burst of samples. None = skip joint."""
    while True:
        answer = live_prompt(
            f"Move {joint_name} to {pose.upper()}, then press Enter (s=skip joint, q=quit): ",
            lambda: render_reader(reader, include_motion=True),
            allowed_keys={"s", "q"},
            interval_s=live_interval_s,
            enabled=live,
        )
        if answer == "q":
            raise KeyboardInterrupt
        if answer == "s":
            return None
        if answer not in {"", "r"}:
            print("Use Enter to capture, s to skip this joint, or q to quit.")
            continue

        print(f"Holding {pose}; settling {settle_s:.2f}s and collecting samples...")
        show_live_for_duration(
            f"{joint_name} {pose}",
            settle_s,
            lambda: render_reader(reader, include_motion=True),
            interval_s=live_interval_s,
            enabled=live,
        )
        reader.clear()
        samples = reader.wait_for_samples(
            sample_count,
            timeout_s=max(2.0, sample_count * max(reader.period_s, 0.02) * 4.0),
        )
        if len(samples) < max(3, sample_count // 2):
            print(
                f"ERROR: got {len(samples)} samples for {joint_name} {pose}; "
                f"recent errors={reader.last_errors()}"
            )
            continue

        result = CaptureResult.from_samples(samples)
        print(
            f"{joint_name} {pose}: raw={result.raw} angle_deg={result.angle_deg:.3f} "
            f"jitter={result.jitter_counts} status=0x{result.status:02x} "
            f"magnet={result.magnet_detected} too_low={result.too_low} "
            f"too_high={result.too_high}"
        )
        if not result.magnet_detected or result.too_low or result.too_high:
            if read_prompt("Status is not ideal. Keep this capture? [y/N]: ") != "y":
                continue
        return result


def build_joint_record(
    name: str,
    encoder_id: int,
    bus: int,
    address: int,
    open_capture: CaptureResult,
    closed_capture: CaptureResult,
) -> dict[str, Any]:
    delta_counts = shortest_delta_counts(closed_capture.raw, open_capture.raw)
    return {
        "name": name,
        "encoder_id": encoder_id,
        "bus": bus,
        "address": f"0x{address:02x}",
        "open_raw": open_capture.raw,
        "closed_raw": closed_capture.raw,
        "open_angle_rad": round(open_capture.angle_rad, 9),
        "closed_angle_rad": round(closed_capture.angle_rad, 9),
        "delta_counts_shortest": delta_counts,
        "delta_angle_rad_shortest": round(counts_to_angle_rad(delta_counts), 9),
        "direction": 1 if delta_counts >= 0 else -1,
        "open_capture": open_capture.to_yaml(),
        "closed_capture": closed_capture.to_yaml(),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def metadata(args: argparse.Namespace, auto_map: bool) -> dict[str, Any]:
    return {
        "created_utc": utc_now(),
        "source": "sensor_board_adb_i2c",
        "address": f"0x{args.address:02x}",
        "counts_per_revolution": COUNTS_PER_REV,
        "sample_period_s": args.period_s,
        "samples_per_capture": args.samples,
        "settle_s": args.settle_s,
        "auto_mapped": auto_map,
        "motion_detect_s": args.detect_s if auto_map else None,
        "motion_threshold_counts": args.move_threshold_counts if auto_map else None,
    }


def merge_and_write(
    output_path: Path,
    fresh_meta: dict[str, Any],
    fresh_joints: dict[str, dict[str, Any]],
    mapping: list[tuple[str, int]],
) -> tuple[list[str], list[str]]:
    """Merge newly calibrated joints into any existing file.

    Returns (recalibrated, preserved). Calibrating a subset must not delete the
    joints that were not touched -- that is why this merges rather than
    overwrites.
    """
    try:
        existing = load_yaml(output_path)
    except yaml.YAMLError as exc:
        # A damaged file must not block recalibration -- recalibrating is how you
        # recover from one. The original was backed up before we got here.
        print(
            f"WARNING: {output_path} is not valid YAML, starting fresh ({exc.__class__.__name__}).",
            file=sys.stderr,
        )
        existing = {}
    old_encoders = existing.get("encoders")

    if not isinstance(old_encoders, dict):
        data = dict(fresh_meta)
        data["mapping"] = [{"name": n, "bus": b} for n, b in mapping]
        data["encoders"] = fresh_joints
        write_yaml(output_path, data)
        return list(fresh_joints), []

    encoders = dict(old_encoders)
    encoders.update(fresh_joints)
    preserved = [n for n in old_encoders if n not in fresh_joints]

    # Keep the previous joint order, appending anything newly added.
    order = [
        n for n in (m.get("name") for m in existing.get("mapping", []) or []) if n in encoders
    ]
    order += [n for n in encoders if n not in order]

    data = dict(fresh_meta)
    data["auto_mapped"] = False if preserved else fresh_meta.get("auto_mapped")
    data["mapping"] = [{"name": n, "bus": encoders[n].get("bus")} for n in order]
    data["encoders"] = {n: encoders[n] for n in order}
    write_yaml(output_path, data)
    return list(fresh_joints), preserved


def backup_existing(path: Path) -> Path | None:
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_suffix(f".{stamp}.bak")
    backup.write_bytes(path.read_bytes())
    return backup


# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--adb-path", default="adb", help="adb executable (default: adb)")
    parser.add_argument(
        "--mapping",
        type=parse_mapping,
        default=None,
        help="Manual joint:bus list, e.g. thumb:5,index_tip:6. Skips auto-detection.",
    )
    parser.add_argument(
        "--joints",
        type=parse_name_list,
        default=parse_name_list(DEFAULT_JOINTS),
        help=f"Joints to calibrate, in order. Default: {DEFAULT_JOINTS}",
    )
    parser.add_argument(
        "--buses",
        type=parse_bus_list,
        default=parse_bus_list(DEFAULT_BUSES),
        help=f"Candidate I2C buses for auto-detection. Default: {DEFAULT_BUSES}",
    )
    parser.add_argument(
        "--address",
        type=lambda text: int(text, 0),
        default=DEFAULT_ADDRESS,
        help="AS5600 I2C address (fixed at 0x36 on this part)",
    )
    parser.add_argument("--period-s", type=float, default=0.02, help="Sample period")
    parser.add_argument("--samples", type=int, default=25, help="Samples averaged per capture")
    parser.add_argument("--settle-s", type=float, default=0.50, help="Settle time before capture")
    parser.add_argument("--detect-s", type=float, default=4.0, help="Motion-detection window")
    parser.add_argument(
        "--move-threshold-counts",
        type=int,
        default=20,
        help="Minimum travel for a confident bus match",
    )
    parser.add_argument("--live-interval-s", type=float, default=0.20)
    parser.add_argument("--no-live", action="store_true", help="Disable the live readout")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output YAML. Default: {default_encoder_endpoints_path()}",
    )
    parser.add_argument("--no-backup", action="store_true", help="Do not back up the previous file")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_path = args.output or default_encoder_endpoints_path()
    live = not args.no_live
    auto_map = args.mapping is None
    mapping: list[tuple[str, int]] = list(args.mapping or [])

    try:
        check_adb(args.adb_path)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    joint_names = list(args.joints) if auto_map else [name for name, _ in mapping]

    print("Glove encoder calibration")
    if auto_map:
        print(f"  joints:          {', '.join(joint_names)}")
        print(f"  candidate buses: {', '.join('i2c-' + str(b) for b in args.buses)}")
    else:
        for idx, (name, bus) in enumerate(mapping):
            print(f"  {idx}: {name} on /dev/i2c-{bus} addr=0x{args.address:02x}")
    print(f"  output:          {output_path}")
    print(f"  live display:    {'enabled' if live else 'disabled'}")

    if not args.no_backup:
        backup = backup_existing(output_path)
        if backup is not None:
            print(f"  backed up previous -> {backup}")

    joints: dict[str, dict[str, Any]] = {}
    remaining_buses = list(args.buses)

    try:
        if auto_map:
            print("Checking sensor-board mux channels for connected encoders...")
            remaining_buses = discover_encoder_buses(args.adb_path, args.buses, args.address)
            if len(remaining_buses) < len(joint_names):
                raise RuntimeError(
                    f"Found {len(remaining_buses)} healthy encoders for {len(joint_names)} joints. "
                    "Check connections or specify the correct --buses."
                )
        for encoder_id, name in enumerate(joint_names):
            if auto_map:
                bus = detect_moving_bus(
                    adb_path=args.adb_path,
                    buses=remaining_buses,
                    address=args.address,
                    period_s=args.period_s,
                    joint_name=name,
                    detect_s=args.detect_s,
                    threshold_counts=args.move_threshold_counts,
                    live=live,
                    live_interval_s=args.live_interval_s,
                )
                remaining_buses.remove(bus)
                mapping.append((name, bus))
            else:
                bus = mapping[encoder_id][1]

            print(f"\n=== {name} ({encoder_id + 1}/{len(joint_names)}) /dev/i2c-{bus} ===")
            reader = StreamReader(
                adb_path=args.adb_path,
                bus=bus,
                address=args.address,
                period_s=args.period_s,
                history_size=max(100, args.samples * 4),
            )
            reader.start()
            try:
                print("Waiting for encoder samples...")
                reader.wait_for_stream(timeout_s=5.0)
                open_capture = capture_pose(
                    reader, name, "open", args.samples, args.settle_s, live, args.live_interval_s
                )
                if open_capture is None:
                    print(f"Skipped {name}.")
                    continue
                closed_capture = capture_pose(
                    reader, name, "closed", args.samples, args.settle_s, live, args.live_interval_s
                )
                if closed_capture is None:
                    print(f"Skipped {name}.")
                    continue
            finally:
                reader.close()

            joints[name] = build_joint_record(
                name=name,
                encoder_id=encoder_id,
                bus=bus,
                address=args.address,
                open_capture=open_capture,
                closed_capture=closed_capture,
            )
            # Write after every joint so an interrupted run keeps its progress.
            merge_and_write(output_path, metadata(args, auto_map), joints, mapping)
            print(f"Wrote partial calibration: {output_path}")

    except KeyboardInterrupt:
        print("\nCalibration interrupted; keeping any captures already written.")
        return 130
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not joints:
        print("\nNothing calibrated.")
        return 1

    recalibrated, preserved = merge_and_write(
        output_path, metadata(args, auto_map), joints, mapping
    )

    print("\nSummary:")
    for name in recalibrated:
        joint = joints[name]
        print(
            f"  {name}: open={joint['open_raw']} closed={joint['closed_raw']} "
            f"delta={joint['delta_counts_shortest']} bus={joint['bus']}"
        )
    if preserved:
        print(f"  preserved from previous run: {', '.join(preserved)}")
    print(f"\nSaved: {output_path}")
    print("Verify every joint responds with: ./diagnostics/read_joints.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
