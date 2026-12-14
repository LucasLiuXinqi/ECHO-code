"""Causal IMU conversion for live SLAM: ECHO IMU daemon samples -> SI samples on the camera clock.

The offline import does this over a whole recording (data_collection/imu_readers.py DaemonAccumulator, imu_clock.py
fit_board_time, import_board.py). Live, every step must use only the past:
  1. chip ticks -> board time: board_us = slope * ticks + offset - period. The slope starts at the chip's nominal
     tick period (register readback) and is refitted by least squares over all reads so far once `slope_after_s` of
     data exists; the offset is the low percentile of read_us - slope * ticks over the last `window_s` (a sample is
     always older than the read that delivered it), as offline with its 30 s windows.
  2. raw counts -> SI with the register scales;
  3. camera clock: t_cam = t_board - imu_time_offset_ns (the camera-IMU calibration);
  4. accelerometer delay: the accel value at t is the accel stream at t + accel_delay_ns (imu_timing.align_accel),
     so a sample is released only once the stream has reached t + accel_delay_ns.
"""
from collections import deque
import math

import numpy as np

TICKS_WRAP = 1 << 32


class LiveClock:
    """Chip ticks -> board microseconds, causally (see the module docstring, step 1)."""

    def __init__(self, tick_us_nominal, period_us, window_s=10.0, slope_after_s=5.0, percentile=1.0):
        self.slope = float(tick_us_nominal)
        self.period_us = float(period_us)
        self.window_us, self.slope_after_us, self.percentile = window_s * 1e6, slope_after_s * 1e6, percentile
        self.recent = deque()                       # (ticks, read_us) inside the offset window
        self.t0 = self.r0 = None
        self.n = 0
        self.sx = self.sy = self.sxx = self.sxy = 0.0
        self.offset = None
        self.last_ticks = None
        self.wraps = 0

    def unwrap(self, chip_ticks):
        if self.last_ticks is not None and chip_ticks < self.last_ticks:
            self.wraps += 1
        self.last_ticks = chip_ticks
        return chip_ticks + self.wraps * TICKS_WRAP

    def add(self, ticks, read_us):
        """Add one sample's unwrapped ticks and read time (us)."""
        if self.t0 is None:
            self.t0, self.r0 = ticks, read_us
        x, y = float(ticks - self.t0), float(read_us - self.r0)
        self.n += 1
        self.sx += x; self.sy += y; self.sxx += x * x; self.sxy += x * y
        if y >= self.slope_after_us and self.n > 10:
            den = self.n * self.sxx - self.sx * self.sx
            if den > 0:
                self.slope = (self.n * self.sxy - self.sx * self.sy) / den
        self.recent.append((ticks, read_us))
        while self.recent and read_us - self.recent[0][1] > self.window_us:
            self.recent.popleft()

    def update_offset(self):
        """Refresh the offset from the window (call once per batch of samples)."""
        if not self.recent:
            return
        t = np.fromiter((a for a, _ in self.recent), dtype=np.float64, count=len(self.recent))
        r = np.fromiter((b for _, b in self.recent), dtype=np.float64, count=len(self.recent))
        self.offset = float(np.percentile(r - self.slope * t, self.percentile))

    def board_us(self, ticks):
        if self.offset is None:
            raise RuntimeError("no clock offset yet")
        return self.slope * ticks + self.offset - self.period_us


class LiveImu:
    """Daemon samples (imu_stream.ImuSample with register info) -> (t_cam_ns, gx, gy, gz, ax, ay, az) in SI.

    `feed(samples)` returns the samples that became final: their accelerometer value is interpolated at
    t + accel_delay_ns, which needs the stream to have reached that time."""

    def __init__(self, imu_time_offset_ns, accel_delay_ns=0, scale_to_si=(1.0,) * 6, **clock_args):
        self.offset_ns = int(imu_time_offset_ns)
        self.delay_ns = int(accel_delay_ns)
        self.scale = np.asarray(scale_to_si, dtype=float)
        self.clock_args = clock_args
        self.clock = None
        self.info = None
        self.pending = deque()                     # (t_cam_ns, 6 values) waiting for the accel delay
        self.history = deque()                     # (t_cam_ns, accel 3) recent accel for interpolation
        self.samples_in = 0
        self.dropped_nonincreasing = 0
        self.last_t = None

    def _start(self, info):
        self.info = info
        period_us = 1e6 / (info.odr_nominal_hz * info.freq_scale)
        self.clock = LiveClock(info.tick_ns / 1000.0, period_us, **self.clock_args)
        self.k = np.array([info.gyro_rad_s_per_lsb] * 3 + [info.accel_m_s2_per_lsb] * 3) * self.scale

    def feed(self, samples):
        if not samples:
            return []
        if self.clock is None:
            info = next((s.info for s in samples if s.info is not None), None)
            if info is None:
                return []                          # units unknown until the daemon's register readback
            self._start(info)
        batch = []
        for s in samples:
            ticks = self.clock.unwrap(s.chip_ticks)
            self.clock.add(ticks, s.read_us)
            batch.append((ticks, np.array(s.gyro_raw + s.accel_raw, dtype=float) * self.k))
        self.clock.update_offset()
        self.samples_in += len(batch)
        out = []
        for ticks, values in batch:
            t = int(round(self.clock.board_us(ticks) * 1000.0)) - self.offset_ns
            if self.last_t is not None and t <= self.last_t:
                self.dropped_nonincreasing += 1    # the offset estimate moved backwards: keep time increasing
                continue
            self.last_t = t
            self.pending.append((t, values))
            self.history.append((t, values[3:6]))
        horizon = self.history[-1][0] if self.history else None
        while self.pending and horizon is not None and self.pending[0][0] + self.delay_ns <= horizon:
            t, values = self.pending.popleft()
            out.append((t, *values[:3], *self._accel_at(t + self.delay_ns)))
        while len(self.history) > 2 and self.history[1][0] < (out[-1][0] if out else -math.inf) + self.delay_ns - 50_000_000:
            self.history.popleft()
        return out

    def _accel_at(self, t):
        h = self.history
        for i in range(len(h) - 1, 0, -1):
            t1, a1 = h[i]
            t0, a0 = h[i - 1]
            if t0 <= t <= t1:
                u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return a0 + u * (a1 - a0)
        return h[-1][1] if t > h[-1][0] else h[0][1]
