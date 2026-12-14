"""AS5600 magnetic encoder: protocol constants, angle math, and a sample reader.

The encoders sit on the sensor board's I2C buses at the AS5600's fixed address
0x36. Because that address is not configurable, two encoders can never share a
bus -- discovery is "which bus answers at 0x36", and a bus number identifies a
joint.

Samples are read by running a polling loop *on the board* inside a single
`adb shell`, streaming results back over stdout. Issuing one `adb shell i2cget`
per sample instead costs ~50 ms of round-trip and caps the rate near 3 Hz.
"""

from __future__ import annotations

import math
import shlex
import statistics
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass

#: The AS5600 reports a 12-bit angle, so a full turn is 4096 counts.
COUNTS_PER_REV = 4096

#: Fixed I2C address. Not configurable -- the chip has no address-select pins.
DEFAULT_ADDRESS = 0x36

# STATUS register (0x0b) bits.
STATUS_MD = 0x20  # magnet detected
STATUS_ML = 0x10  # magnet too weak (airgap too large)
STATUS_MH = 0x08  # magnet too strong (airgap too small)

# Register addresses.
REG_STATUS = 0x0B
REG_RAW_ANGLE_HI = 0x0C
REG_RAW_ANGLE_LO = 0x0D
REG_AGC = 0x1A
REG_MAGNITUDE = 0x1B


@dataclass
class Sample:
    status: int
    raw: int
    monotonic_s: float
    board_s: float | None = None     # the board's own read time, when it came through the encoder daemon


def raw_to_angle_rad(raw: int) -> float:
    return raw * 2.0 * math.pi / COUNTS_PER_REV


def counts_to_angle_rad(counts: int) -> float:
    """Convert a signed count delta to radians (same scale, no wrapping)."""
    return counts * 2.0 * math.pi / COUNTS_PER_REV


def raw_to_angle_deg(raw: int) -> float:
    return raw * 360.0 / COUNTS_PER_REV


def shortest_delta_counts(end_raw: int, start_raw: int) -> int:
    """Signed distance from start to end, taking the short way around the circle.

    A joint whose travel straddles the encoder's zero crossing would otherwise
    read as nearly a full revolution in the wrong direction.
    """
    delta = int(end_raw) - int(start_raw)
    half = COUNTS_PER_REV // 2
    if delta > half:
        delta -= COUNTS_PER_REV
    elif delta < -half:
        delta += COUNTS_PER_REV
    return delta


def trimmed_average(values: list[int]) -> float:
    """Mean with the outer 10% discarded, to reject I2C read glitches."""
    if not values:
        raise RuntimeError("no samples available")
    ordered = sorted(values)
    if len(ordered) >= 10:
        trim = max(1, len(ordered) // 10)
        ordered = ordered[trim:-trim]
    return statistics.fmean(ordered)


def status_text(status: int) -> str:
    flags = ["MD" if status & STATUS_MD else "no-mag"]
    if status & STATUS_ML:
        flags.append("low")
    if status & STATUS_MH:
        flags.append("high")
    return ",".join(flags)


def magnet_healthy(status: int) -> bool:
    """True when the magnet is detected and the airgap is in range."""
    return bool(status & STATUS_MD) and not (status & (STATUS_ML | STATUS_MH))


@dataclass
class CaptureResult:
    """One held-pose measurement: an averaged raw count plus its diagnostics.

    `jitter_counts` is the peak-to-peak spread of the burst. A large value means
    the joint was still moving or the airgap is marginal, and the averaged
    endpoint should not be trusted.
    """

    raw: int
    angle_rad: float
    angle_deg: float
    samples: int
    jitter_counts: int
    status: int
    magnet_detected: bool
    too_low: bool
    too_high: bool

    @classmethod
    def from_samples(cls, samples: list[Sample]) -> CaptureResult:
        if not samples:
            raise ValueError("cannot build a capture from zero samples")
        raw_values = [sample.raw for sample in samples]
        raw = int(round(trimmed_average(raw_values)))
        status = samples[-1].status
        return cls(
            raw=raw,
            angle_rad=raw_to_angle_rad(raw),
            angle_deg=raw_to_angle_deg(raw),
            samples=len(samples),
            jitter_counts=max(raw_values) - min(raw_values),
            status=status,
            magnet_detected=bool(status & STATUS_MD),
            too_low=bool(status & STATUS_ML),
            too_high=bool(status & STATUS_MH),
        )

    def to_yaml(self) -> dict[str, object]:
        return {
            "raw": self.raw,
            "angle_rad": round(self.angle_rad, 9),
            "angle_deg": round(self.angle_deg, 6),
            "samples": self.samples,
            "jitter_counts": self.jitter_counts,
            "status": f"0x{self.status:02x}",
            "magnet_detected": self.magnet_detected,
            "too_low": self.too_low,
            "too_high": self.too_high,
        }


def unwrapped_range_counts(samples: list[Sample]) -> int:
    """Total travel across a sample run, unwrapped through the zero crossing.

    Used to decide which encoder moved while a single joint was being waggled.
    """
    if len(samples) < 2:
        return 0
    unwrapped = 0
    low = 0
    high = 0
    previous = samples[0].raw
    for sample in samples[1:]:
        unwrapped += shortest_delta_counts(sample.raw, previous)
        low = min(low, unwrapped)
        high = max(high, unwrapped)
        previous = sample.raw
    return high - low


def in_calibrated_arc(raw: int, open_raw: int, closed_raw: int, margin: float = .08) -> bool:
    """Whether `raw` lies on the short arc from open to closed, widened by `margin` of the span."""
    span = shortest_delta_counts(closed_raw, open_raw)
    pad = abs(span) * margin
    low = open_raw if span > 0 else closed_raw
    return (raw - int(round(low - pad))) % COUNTS_PER_REV <= abs(span) + 2 * pad


def direction_state(raw: int, open_raw: int, closed_raw: int, margin: float = .08) -> str:
    """'CAL', 'MIRROR' or '?' for one reading.

    An AS5600 whose DIR input changes state counts the other way, so every
    reading becomes 4095 - raw (seen on the glove's ring_main, 2026-10-23).
    CAL: inside the calibrated range. MIRROR: inside the mirror of that range,
    i.e. flipped since calibration. '?': in neither (an external field, or the
    joint well past its endpoints), or in both when the two ranges overlap.
    """
    top = COUNTS_PER_REV - 1
    cal = in_calibrated_arc(raw, open_raw, closed_raw, margin)
    mirror = in_calibrated_arc(raw, top - open_raw, top - closed_raw, margin)
    if cal and not mirror:
        return 'CAL'
    if mirror and not cal:
        return 'MIRROR'
    return '?'


def normalize(raw: int, open_raw: int, closed_raw: int) -> float:
    """Map a raw count to 0.0 (open) .. 1.0 (closed), clamped.

    Both the span and the offset go the short way around, so joints that cross
    the encoder's wrap point normalize correctly.
    """
    span = shortest_delta_counts(closed_raw, open_raw)
    if span == 0:
        raise ValueError("open_raw and closed_raw are identical; recalibrate")
    offset = shortest_delta_counts(raw, open_raw)
    return max(0.0, min(1.0, offset / span))


class StreamReader:
    """Streams samples from one AS5600 by running a poll loop on the board.

    The remote loop terminates on its own when this end closes the stream: the
    board-side `echo` fails on the broken pipe. Nothing is left running there.
    """

    def __init__(
        self,
        adb_path: str,
        bus: int,
        address: int = DEFAULT_ADDRESS,
        period_s: float = 0.02,
        history_size: int = 200,
    ) -> None:
        self.adb_path = adb_path
        self.bus = bus
        self.address = address
        self.period_s = period_s
        self.samples: deque[Sample] = deque(maxlen=history_size)
        self.errors: deque[str] = deque(maxlen=10)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.process: subprocess.Popen[str] | None = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    #: The magnet status is re-read every this many samples and repeated in
    #: between. Every busybox `i2cget` is a process start on the board's single
    #: core, which also encodes both cameras, and that start, not the I2C
    #: transfer, sets the sample rate.
    STATUS_EVERY = 5

    def script(self) -> str:
        """Board-side poll loop.

        The raw angle is one SMBus word read of 0x0c..0x0d (low byte = 0x0c,
        the high nibble), instead of two byte reads: on 2026-10-23 three
        `i2cget` per sample gave 16.7 Hz for one encoder and 5.3 Hz each for
        five; a word read costs 9.8 ms against 27.8 ms for the three.
        """
        period = max(0.001, self.period_s)
        return f"""
BUS={self.bus}
ADDR=0x{self.address:02x}
PERIOD={shlex.quote(f"{period:.6f}")}
N=0
STATUS=0xff
while true; do
  W=$(i2cget -y "$BUS" "$ADDR" 0x{REG_RAW_ANGLE_HI:02x} w 2>/dev/null) || {{ echo ERR raw; sleep "$PERIOD"; continue; }}
  if [ "$N" -eq 0 ]; then
    STATUS=$(i2cget -y "$BUS" "$ADDR" 0x{REG_STATUS:02x} 2>/dev/null) || STATUS=0xff
  fi
  N=$(( (N + 1) % {self.STATUS_EVERY} ))
  RAW=$(( ((W & 0x0f) << 8) | ((W >> 8) & 0xff) ))
  printf "%s %d\\n" "$STATUS" "$RAW"
  sleep "$PERIOD"
done
""".strip()

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.thread.join(timeout=2.0)

    def __enter__(self) -> StreamReader:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def run(self) -> None:
        try:
            self.process = subprocess.Popen(
                [self.adb_path, "shell", self.script()],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced via last_errors()
            with self.lock:
                self.errors.append(f"failed to start adb: {exc}")
            return

        assert self.process.stdout is not None
        for line in self.process.stdout:
            if self.stop.is_set():
                break
            text = line.strip().replace("\r", "")
            if not text:
                continue
            parts = text.split()
            if len(parts) != 2 or parts[0] == "ERR":
                with self.lock:
                    self.errors.append(text)
                continue
            try:
                sample = Sample(
                    status=int(parts[0], 0),
                    raw=int(parts[1], 0) & 0x0FFF,
                    monotonic_s=time.monotonic(),
                )
            except ValueError:
                with self.lock:
                    self.errors.append(text)
                continue
            with self.lock:
                self.samples.append(sample)

    def clear(self) -> None:
        with self.lock:
            self.samples.clear()

    def recent(self, count: int) -> list[Sample]:
        with self.lock:
            return list(self.samples)[-count:]

    def wait_for_samples(self, count: int, timeout_s: float) -> list[Sample]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            samples = self.recent(count)
            if len(samples) >= count:
                return samples
            time.sleep(0.01)
        return self.recent(count)

    def wait_for_stream(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.recent(1):
                return
            time.sleep(0.05)
        raise RuntimeError(
            f"no samples arrived on bus {self.bus}; recent errors={self.last_errors()}"
        )

    def last_errors(self) -> list[str]:
        with self.lock:
            return list(self.errors)


def probe(adb_path: str, bus: int, address: int = DEFAULT_ADDRESS, timeout_s: float = 5.0) -> Sample:
    """Read a single sample, for presence and magnet-health checks."""
    reader = StreamReader(adb_path=adb_path, bus=bus, address=address, period_s=0.02)
    reader.start()
    try:
        reader.wait_for_stream(timeout_s=timeout_s)
        samples = reader.recent(1)
        if not samples:
            raise RuntimeError(f"no AS5600 responding on bus {bus}")
        return samples[-1]
    finally:
        reader.close()


def require_healthy_magnet(adb_path: str, bus: int, address: int = DEFAULT_ADDRESS) -> int:
    """Raise unless the encoder on `bus` has a healthy magnet. Returns its status.

    Sweeping against an encoder with no magnet produces plausible-looking
    garbage rather than an error, so this is checked before anything moves.
    """
    sample = probe(adb_path, bus, address)
    if not magnet_healthy(sample.status):
        raise RuntimeError(
            f"bus {bus} magnet is not healthy (status=0x{sample.status:02x} "
            f"[{status_text(sample.status)}]). Fix the magnet and airgap before "
            "sweeping -- a sweep against a bad magnet silently records noise."
        )
    return sample.status


def check_adb(adb_path: str = "adb") -> None:
    """Fail early and clearly when the sensor board is not reachable."""
    try:
        result = subprocess.run(
            [adb_path, "devices"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"'{adb_path}' not found. Install the Android platform tools, or pass "
            "--adb-path."
        ) from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("'adb devices' timed out; is the adb server wedged?") from None

    attached = [
        line.split()[0]
        for line in result.stdout.splitlines()[1:]
        if line.strip() and line.split()[-1] == "device"
    ]
    if not attached:
        raise RuntimeError(
            "no adb device attached. Connect the sensor board and check "
            f"'{adb_path} devices'."
        )
