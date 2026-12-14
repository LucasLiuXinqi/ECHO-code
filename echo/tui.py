"""Terminal helpers for interactive calibration.

Calibration is hands-on: you hold a joint at a pose and watch the raw count
settle before capturing. These render a live single-line readout while still
accepting keypresses.

Input is read from /dev/tty rather than stdin so the prompts keep working when
the script's stdout is piped to a log.
"""

from __future__ import annotations

import select
import shutil
import sys
import termios
import time
import tty as tty_mod
from typing import Callable

from echo.as5600 import (
    StreamReader,
    raw_to_angle_deg,
    status_text,
    unwrapped_range_counts,
)


def read_prompt(prompt: str) -> str:
    try:
        with open("/dev/tty", "r", encoding="utf-8") as tty:
            print(prompt, end="", flush=True)
            return tty.readline().strip().lower()
    except OSError:
        return input(prompt).strip().lower()


def fit_status_line(text: str) -> str:
    """Collapse whitespace and truncate to the terminal width."""
    width = shutil.get_terminal_size((100, 20)).columns
    if width <= 4:
        return text
    text = " ".join(text.split())
    if len(text) <= width - 1:
        return text
    return text[: max(0, width - 4)] + "..."


def live_prompt(
    prompt: str,
    renderer: Callable[[], str],
    *,
    allowed_keys: set[str],
    interval_s: float = 0.20,
    enabled: bool = True,
) -> str:
    """Prompt while refreshing a live readout in place.

    Returns "" for Enter, or the lowercased key if it is in allowed_keys.
    """
    if not enabled:
        return read_prompt(prompt)

    try:
        tty_file = open("/dev/tty", "r", encoding="utf-8")
    except OSError:
        print(f"{prompt}{renderer()}")
        return input().strip().lower()

    with tty_file:
        fd = tty_file.fileno()
        old_attrs = termios.tcgetattr(fd)
        try:
            tty_mod.setcbreak(fd)
            while True:
                text = fit_status_line(f"{prompt} {renderer()}")
                sys.stdout.write(f"\r\033[K{text}")
                sys.stdout.flush()
                ready, _write, _err = select.select([tty_file], [], [], interval_s)
                if not ready:
                    continue
                while True:
                    char = tty_file.read(1)
                    if char in {"\x03", "\x04"}:
                        raise KeyboardInterrupt
                    if char in {"\r", "\n"}:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        return ""
                    key = char.lower()
                    if key in allowed_keys:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                        return key
                    more, _, _ = select.select([tty_file], [], [], 0)
                    if not more:
                        break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()


def show_live_for_duration(
    label: str,
    duration_s: float,
    renderer: Callable[[], str],
    *,
    interval_s: float = 0.20,
    enabled: bool = True,
) -> None:
    """Render a countdown with a live readout for duration_s."""
    if not enabled:
        time.sleep(duration_s)
        return
    deadline = time.monotonic() + duration_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        text = fit_status_line(f"{label} {remaining:4.1f}s | {renderer()}")
        sys.stdout.write(f"\r\033[K{text}")
        sys.stdout.flush()
        time.sleep(min(interval_s, remaining))
    sys.stdout.write("\n")
    sys.stdout.flush()


def render_reader(reader: StreamReader, *, include_motion: bool = True) -> str:
    samples = reader.recent(1000)
    if not samples:
        return "waiting for samples"
    latest = samples[-1]
    parts = [
        f"raw={latest.raw:4d}",
        f"angle={raw_to_angle_deg(latest.raw):7.2f}deg",
        f"status=0x{latest.status:02x}({status_text(latest.status)})",
    ]
    if include_motion:
        parts.append(f"move={unwrapped_range_counts(samples):4d}")
    return " ".join(parts)


def render_motion_readers(readers: dict[int, StreamReader]) -> str:
    chunks = []
    for bus in sorted(readers):
        samples = readers[bus].recent(1000)
        if not samples:
            chunks.append(f"{bus}:wait")
            continue
        latest = samples[-1]
        movement = unwrapped_range_counts(samples)
        chunks.append(f"{bus}:r{latest.raw:04d}/m{movement:04d}/{status_text(latest.status)}")
    return " ".join(chunks)
