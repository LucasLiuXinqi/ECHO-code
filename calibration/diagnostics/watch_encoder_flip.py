#!/usr/bin/env python3
"""Watch one glove encoder live for an AS5600 direction flip.

A flip reverses the chip's counting direction (its DIR pin), so every raw
reading becomes 4095 - raw. Each reading is classified by where it lies:

* CAL     inside the calibrated range (a small margin either side): counting
          as at calibration.
* MIRROR  inside the mirror of that range: flipped since calibration.
* ?       in neither (an external field, or the joint past its endpoints), or
          in both when the two ranges overlap (a joint whose travel straddles
          raw 0 or 2048); the state is then unknown from one reading.

Every change of state is printed on its own line, and a single-sample jump to
about 4095 - raw is marked as a FLIP. The status line also shows the travel
fraction with the calibration (`cal`) and with its mirror (`mir`).

    watch_encoder_flip.py --joint ring_main            # bus from the calibration
    watch_encoder_flip.py --joint ring_main --log ring_main_flip.csv
"""
from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from echo.as5600 import (  # noqa: E402
    StreamReader, check_adb, direction_state, in_calibrated_arc, magnet_healthy, normalize, status_text,
)
from echo.config import default_encoder_endpoints_path, load_yaml  # noqa: E402


def classify(raw: int, open_raw: int, closed_raw: int, margin: float = .08) -> str:
    """'CAL', 'MIRROR' or '?' for one reading (see the module docstring)."""
    return direction_state(raw, open_raw, closed_raw, margin)


def in_range(raw: int, open_raw: int, closed_raw: int, margin: float = .08) -> bool:
    return in_calibrated_arc(raw, open_raw, closed_raw, margin)


def is_flip(prev: int, raw: int, min_jump: int = 300, tolerance: int = 60) -> bool:
    """A sample-to-sample jump that lands near the mirror of the previous value."""
    jump = abs((raw - prev + 2048) % 4096 - 2048)
    mirror = 4095 - prev
    return jump >= min_jump and abs((raw - mirror + 2048) % 4096 - 2048) <= tolerance


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--joint', default='ring_main')
    ap.add_argument('--bus', type=int, default=None, help='Override the bus from the calibration file')
    ap.add_argument('--config', type=Path, default=None, help='Glove calibration YAML')
    ap.add_argument('--rate', type=float, default=10., help='Display rate, Hz (sampling is 50 Hz)')
    ap.add_argument('--log', type=Path, default=None, help='CSV of every sample')
    ap.add_argument('--adb-path', default='adb')
    args = ap.parse_args()

    cal = load_yaml(args.config or default_encoder_endpoints_path())['encoders'][args.joint]
    bus = args.bus if args.bus is not None else int(cal['bus'])
    o, c = int(cal['open_raw']), int(cal['closed_raw'])
    print(f'{args.joint}: bus {bus}, calibrated {o}..{c}, mirror {4095 - o}..{4095 - c}')
    if classify(o, o, c) != 'CAL' or classify(c, o, c) != 'CAL':
        print('  note: the calibrated range and its mirror overlap, so some readings will show ?')
    print('Open and close the joint fully. Ctrl-C stops.\n')

    check_adb(args.adb_path)
    reader = StreamReader(args.adb_path, bus, period_s=0.02, history_size=20_000)
    reader.start()
    writer = None
    flips = 0
    try:
        reader.wait_for_stream(timeout_s=5)
        if args.log:
            f = args.log.open('w', newline='')
            writer = csv.writer(f)
            writer.writerow(['t_s', 'raw', 'status', 'state', 'q_cal', 'q_mirror', 'jump_flip'])
        t0 = time.monotonic()
        seen = t0
        prev = None
        state = None        # last definite state, CAL or MIRROR
        changes = []        # (t, from, to) for every change of definite state
        last_print = 0.
        while True:
            samples = [s for s in reader.recent(200) if s.monotonic_s > seen]
            for s in samples:
                seen = s.monotonic_s
                t = s.monotonic_s - t0
                q_cal = normalize(s.raw, o, c)
                q_mir = normalize(4095 - s.raw, o, c)
                now = classify(s.raw, o, c)
                jump = prev is not None and is_flip(prev, s.raw)
                if jump:
                    flips += 1
                if now != '?' and now != state:
                    if state is not None:
                        changes.append((t, state, now))
                        how = 'single-sample jump' if jump else 'not a single jump'
                        print(f'\n*** {state} -> {now} at {t:.2f} s: raw {prev} -> {s.raw} ({how})')
                    state = now
                if writer:
                    writer.writerow([f'{t:.3f}', s.raw, f'0x{s.status:02x}', now,
                                     f'{q_cal:.4f}', f'{q_mir:.4f}', int(jump)])
                prev = s.raw
                if s.monotonic_s - last_print >= 1 / args.rate:
                    last_print = s.monotonic_s
                    health = 'ok' if magnet_healthy(s.status) else status_text(s.status)[:6]
                    print(f'\r{t:6.1f}s raw {s.raw:4d} {now:6s} cal {q_cal:4.2f} mir {q_mir:4.2f} '
                          f'mag {health:6s} changes {len(changes)}  ', end='', flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl-C must not cut the summary
        print()
        print(f'state changes: {len(changes)} ({flips} as single-sample jumps); '
              f'final state: {state or "unknown"}' +
              ('  <- FLIPPED: teleop would run this joint backwards; recalibrate or fix the DIR pin'
               if state == 'MIRROR' else ''))
    finally:
        reader.close()
        if writer:
            f.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
