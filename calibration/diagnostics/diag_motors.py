#!/usr/bin/env python3
"""Diagnose dropped status packets on the motor bus.

Pings each servo repeatedly with TORQUE OFF (nothing moves), then reads a full
status snapshot. This separates the two causes of a servo that stops replying:

  * fails even at rest, unloaded  -> wiring, connector, or power fault
  * ~100% here but drops in use   -> overload protection tripping under load
                                     (current_limit too low, or the joint binds)

Also flags any motor resting OUTSIDE its calibrated range, which blocks the
controller from starting.

Run with teleop stopped -- the serial port can only be held by one process.

Examples:
    ./diag_motors.py                # every motor
    ./diag_motors.py --ids 5 4      # just index_tip and ring_tip
    ./diag_motors.py --pings 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from echo.motorbus import HLSBus, MotorBusError  # noqa: E402
from echo.motorconfig import (  # noqa: E402
    MotorConfigError,
    load_motor_config,
    position_limit,
    resolve_baud,
    resolve_port,
)


def verdict_for(rate: float) -> str:
    if rate >= 99.5:
        return "OK"
    if rate >= 80.0:
        return "FLAKY"
    return "BAD LINK"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ids", type=int, nargs="*", help="Only these servo IDs")
    parser.add_argument("--pings", type=int, default=200, help="Pings per motor")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baud", type=int, default=None)
    args = parser.parse_args()

    try:
        cfg, _path = load_motor_config(args.config)
        port = resolve_port(cfg, args.port)
        baud = resolve_baud(cfg, args.baud)
    except MotorConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    motors = [
        m
        for m in cfg["motors"]
        if isinstance(m, dict) and (args.ids is None or int(m["servo_id"]) in args.ids)
    ]
    if not motors:
        print("No motors matched.", file=sys.stderr)
        return 2

    print(f"port={port} baud={baud}   {args.pings} pings per motor, torque OFF\n")
    problems: list[str] = []

    try:
        with HLSBus(port, baud) as bus:
            for motor in motors:
                servo_id = int(motor["servo_id"])
                name = str(motor["name"])

                # Torque off first so nothing moves during the test.
                try:
                    bus.enable_torque(servo_id, False)
                except MotorBusError:
                    pass

                ok = sum(1 for _ in range(args.pings) if bus.ping(servo_id))
                rate = 100.0 * ok / args.pings
                verdict = verdict_for(rate)

                print(f"=== {name:12} ID {servo_id:<3} {str(motor.get('model','?')):9} ===")
                print(f"    ping: {ok}/{args.pings} ok ({rate:5.1f}%)  ->  {verdict}")
                if verdict != "OK":
                    problems.append(f"{name}: link {verdict.lower()} ({rate:.1f}%)")

                try:
                    fb = bus.feedback(servo_id)
                    print(
                        f"    pos={fb.position}  load={fb.load}  current={fb.current_ma}mA  "
                        f"temp={fb.temperature_c}C  volt={fb.voltage_v:.1f}V"
                    )
                    if fb.temperature_c > 65:
                        problems.append(
                            f"{name}: {fb.temperature_c}C -- likely already tripped; "
                            "power-cycle to clear the latch"
                        )
                    try:
                        limit = position_limit(motor)
                        inside = limit.contains(fb.position)
                        print(
                            f"    calibrated range {limit.low}..{limit.high}  "
                            f"-> {'inside' if inside else 'OUTSIDE'}"
                        )
                        if not inside:
                            problems.append(
                                f"{name}: resting at {fb.position}, outside "
                                f"{limit.low}..{limit.high} -- the controller will refuse to start"
                            )
                    except MotorConfigError as exc:
                        print(f"    range: {exc}")
                except MotorBusError as exc:
                    print(f"    status read failed: {exc}")
                    problems.append(f"{name}: status read failed")
                print()
    except MotorBusError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if problems:
        print("Problems found:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("All motors responded reliably and sit inside their calibrated range.")

    print("\nInterpretation:")
    print("  ~100% ping here but drops under load -> overload. Raise that joint's")
    print("      current_limit / torque_limit, and check it is not binding.")
    print("  FLAKY or BAD LINK at rest -> wiring. Reseat the daisy-chain connector")
    print("      and check the shared V+ on that servo.")
    print("  temp > 65C -> it already tripped; power-cycle to clear the latch.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
