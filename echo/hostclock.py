"""Names for the recording host's clock (CLOCK_MONOTONIC), old and new.

From 2026-11-03, new recordings call the recording host's CLOCK_MONOTONIC
`host_monotonic`, stamp events `t_host_ns`, and write the host's name next to it. Earlier recordings call
the same clock `jetson_monotonic` and their columns `*_jetson_ns`. They were made on the Jetson, and some on
the workstation, where the old name was already wrong. Old files stay as written. Readers pass rows through
`host_keys` so code only uses the new names.
"""
from __future__ import annotations

import socket

HOST_CLOCK = "host_monotonic"
LEGACY_HOST_CLOCK = "jetson_monotonic"
HOST_CLOCKS = (HOST_CLOCK, LEGACY_HOST_CLOCK)

# Old key -> new key, for the step events, frames.csv, encoders.csv and clock-mapping fields that carry the name.
LEGACY_KEYS = {
    "t_jetson_ns": "t_host_ns",
    "t_frame_jetson_ns": "t_frame_host_ns",
    "dequeue_jetson_ns": "dequeue_host_ns",
    "receive_jetson_ns": "receive_host_ns",
    "host_receive_jetson_ns": "host_receive_ns",
    "t0_jetson_ns": "t0_host_ns",
    "stamp_on_jetson_monotonic": "stamp_on_host_monotonic",
}


def host_name() -> str:
    """The recording host's name, written next to `host_monotonic` (the clock is only meaningful on that host)."""
    return socket.gethostname()


def host_keys(row: dict) -> dict:
    """`row` with its legacy `*_jetson_ns` keys renamed to their `*_host_ns` forms; a new key already present wins.
    The input row is returned unchanged when it has no legacy key."""
    if not any(k in LEGACY_KEYS for k in row):
        return row
    out = {}
    for k, v in row.items():
        new = LEGACY_KEYS.get(k)
        if new is None:
            out[k] = v
        elif new not in row:
            out[new] = v
    return out
