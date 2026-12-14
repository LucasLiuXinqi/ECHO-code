"""Map LSM6DSV chip timestamps onto the board clock, offline, from a whole record.

The daemon stamps every sample with the chip's own 32-bit tick counter and with
the CLOCK_MONOTONIC time of the FIFO read that delivered it. A sample is always
older than the read that delivered it, so `read_us - slope * ticks` is an upper
bound on the true clock offset, and its lower percentile over a window is the
offset plus the (small, fairly constant) read latency. The slope is fitted over
the whole record; the offset is tracked per window so slow oscillator drift
with temperature does not accumulate into tens of milliseconds over long
episodes.

The daemon emits a sample when it sees the first FIFO word of the *next* slot,
so the delivering read is at least one sample period after the sample. That
period is subtracted. What remains is bus latency, well under a millisecond,
plus whatever constant offset the camera-IMU calibration absorbs anyway.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClockFit:
    slope_us_per_tick: float
    tick_ns: float
    freq_scale_vs_nominal: float
    window_s: float
    window_center_ticks: list[float]
    window_offset_us: list[float]
    latency_p1_us: float
    latency_p50_us: float
    latency_p99_us: float
    period_us: float
    samples: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def unwrap_ticks(chip_ticks) -> np.ndarray:
    """Unwrap the 32-bit tick counter; returns int64."""
    t = np.asarray(chip_ticks, dtype=np.int64)
    if len(t) == 0:
        return t
    wraps = np.cumsum(np.diff(t, prepend=t[0]) < 0)
    return t + wraps * (1 << 32)


def fit_board_time(chip_ticks, read_us, period_us, *, tick_ns_nominal=1e9 / 46080.0, window_s=30.0,
                   percentile=1.0):
    """Return (board_us per sample as float64 array, ClockFit).

    `chip_ticks` must already be unwrapped and increasing; `read_us` is the
    daemon's read time per sample; `period_us` the nominal sample period.
    """
    ticks = np.asarray(chip_ticks, dtype=np.float64)
    reads = np.asarray(read_us, dtype=np.float64)
    if len(ticks) < 10:
        raise ValueError("too few samples for a clock fit")
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("chip ticks must increase")
    t0, r0 = ticks[0], reads[0]
    slope = float(np.polyfit(ticks - t0, reads - r0, 1)[0])  # us per tick
    upper = reads - slope * ticks  # offset upper bounds
    window_ticks = window_s * 1e6 / slope
    edges = np.arange(ticks[0], ticks[-1] + window_ticks, window_ticks)
    centers, offsets = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ticks >= lo) & (ticks < hi)
        if sel.sum() < 50:
            continue
        centers.append(float(ticks[sel].mean()))
        offsets.append(float(np.percentile(upper[sel], percentile)))
    if not centers:
        centers, offsets = [float(ticks.mean())], [float(np.percentile(upper, percentile))]
    if len(centers) == 1:
        offset = np.full(len(ticks), offsets[0])
    else:
        offset = np.interp(ticks, centers, offsets)
    board = slope * ticks + offset - period_us
    latency = upper - np.interp(ticks, centers, offsets) if len(centers) > 1 else upper - offsets[0]
    fit = ClockFit(
        slope_us_per_tick=slope, tick_ns=slope * 1e3, freq_scale_vs_nominal=tick_ns_nominal / (slope * 1e3),
        window_s=window_s, window_center_ticks=centers, window_offset_us=offsets,
        latency_p1_us=float(np.percentile(latency, 1)), latency_p50_us=float(np.percentile(latency, 50)),
        latency_p99_us=float(np.percentile(latency, 99)), period_us=period_us, samples=len(ticks),
    )
    return board, fit
