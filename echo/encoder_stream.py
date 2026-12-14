"""Host-side reader for the board encoder daemon.

`firmware/encoder_daemon` runs on the sensor board, samples one or several
AS5600s over I2C, and serves length-prefixed frames on a TCP port. This is the
other end: connect, decode, and get `EncoderSample`s out. `DaemonEncoders`
splits a several-encoder stream (the glove) into per-bus readers that stand in
for `echo.as5600.StreamReader`.

Why this exists alongside the `adb shell i2cget` path in `as5600.py`: they suit
different jobs. The adb path needs no board-side deployment and is fine for
calibration, where you hold a pose and average a burst. The daemon samples at a
fixed rate with board-native `CLOCK_MONOTONIC` timestamps and pushes over a
socket, which is what a teleop loop needs.

    with EncoderStream("10.36.219.2", 9001) as stream:
        for sample in stream:
            print(sample.encoder_id, sample.raw_counts, sample.angle_rad)

The wire format is the vendor's UMI framing, kept so an existing recorder can
read the same stream unchanged. It is only a header, not a dependency: a
different board would change `FRAME_MAGIC` and nothing else.

    8-byte prefix : magic uint32 LE, payload_size uint32 LE
    payload       : msgpack fixmap, unsigned-int keys, minimal-width uints
                    1=stream_id 2=message_type 3=sequence 4=timestamp_us
                    100=encoder_id 101=raw_counts 102=status 103=read_ok
"""

from __future__ import annotations

import re
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Iterator

from echo.as5600 import COUNTS_PER_REV, magnet_healthy, raw_to_angle_rad, status_text

#: "UMI3" little-endian. Change this and the daemon's UMI_MAGIC together.
FRAME_MAGIC = 0x33494D55
#: Message type the daemon stamps on every encoder frame.
MESSAGE_TYPE_ENCODER = 8
#: Default TCP port from `start_enc_daemon.sh`.
DEFAULT_PORT = 9001

PREFIX_SIZE = 8
#: The daemon's sentinels when an I2C read fails; `read_ok` is 0 alongside them.
STATUS_READ_FAIL = 0xFF
RAW_INVALID = 0xFFFF

#: Payload is a fixed 8-entry map of small ints -- a real frame is well under
#: this. Anything larger means the stream is desynced, not that a frame is big.
MAX_PAYLOAD_SIZE = 1024

_KEY_STREAM_ID = 1
_KEY_MESSAGE_TYPE = 2
_KEY_SEQUENCE = 3
_KEY_TIMESTAMP_US = 4
_KEY_ENCODER_ID = 100
_KEY_RAW_COUNTS = 101
_KEY_STATUS = 102
_KEY_READ_OK = 103


class FrameError(ValueError):
    """A frame could not be decoded."""


@dataclass(frozen=True)
class EncoderSample:
    """One AS5600 reading as the board saw it."""

    stream_id: int
    sequence: int
    timestamp_us: int
    encoder_id: int
    raw_counts: int
    status: int
    read_ok: bool

    @property
    def angle_rad(self) -> float:
        """Absolute angle. Meaningless when `read_ok` is False."""
        return raw_to_angle_rad(self.raw_counts)

    @property
    def magnet_ok(self) -> bool:
        return self.read_ok and magnet_healthy(self.status)

    @property
    def status_text(self) -> str:
        return status_text(self.status)

    @property
    def valid(self) -> bool:
        """True when this sample can be trusted as a real angle."""
        return (
            self.read_ok
            and self.raw_counts != RAW_INVALID
            and 0 <= self.raw_counts < COUNTS_PER_REV
        )


def _decode_uint(data: bytes, offset: int) -> tuple[int, int]:
    """Decode one msgpack unsigned int. Returns (value, next_offset).

    Only the encodings the daemon emits are accepted. Anything else means the
    stream is not what it claims to be, and guessing would turn a framing bug
    into plausible-looking wrong numbers.
    """
    if offset >= len(data):
        raise FrameError("payload ended mid-value")
    marker = data[offset]
    if marker <= 0x7F:  # positive fixint
        return marker, offset + 1
    widths = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}
    if marker not in widths:
        raise FrameError(f"unsupported msgpack marker 0x{marker:02x} at byte {offset}")
    width = widths[marker]
    start = offset + 1
    end = start + width
    if end > len(data):
        raise FrameError(f"payload ended mid-value at byte {offset}")
    return int.from_bytes(data[start:end], "big"), end


def decode_payload(payload: bytes) -> EncoderSample:
    """Decode one msgpack payload into a sample."""
    if not payload:
        raise FrameError("empty payload")
    header = payload[0]
    if header & 0xF0 != 0x80:
        raise FrameError(f"payload is not a msgpack fixmap (first byte 0x{header:02x})")

    fields: dict[int, int] = {}
    offset = 1
    for _ in range(header & 0x0F):
        key, offset = _decode_uint(payload, offset)
        value, offset = _decode_uint(payload, offset)
        fields[key] = value

    message_type = fields.get(_KEY_MESSAGE_TYPE)
    if message_type != MESSAGE_TYPE_ENCODER:
        raise FrameError(
            f"expected encoder message type {MESSAGE_TYPE_ENCODER}, got {message_type}. "
            "This port is probably carrying a different stream."
        )
    missing = [
        key
        for key in (_KEY_SEQUENCE, _KEY_TIMESTAMP_US, _KEY_ENCODER_ID, _KEY_RAW_COUNTS)
        if key not in fields
    ]
    if missing:
        raise FrameError(f"payload is missing required keys: {missing}")

    return EncoderSample(
        stream_id=fields.get(_KEY_STREAM_ID, 0),
        sequence=fields[_KEY_SEQUENCE],
        timestamp_us=fields[_KEY_TIMESTAMP_US],
        encoder_id=fields[_KEY_ENCODER_ID],
        raw_counts=fields[_KEY_RAW_COUNTS],
        status=fields.get(_KEY_STATUS, STATUS_READ_FAIL),
        read_ok=bool(fields.get(_KEY_READ_OK, 0)),
    )


def decode_frame(frame: bytes) -> EncoderSample:
    """Decode one complete frame, prefix included."""
    if len(frame) < PREFIX_SIZE:
        raise FrameError("frame shorter than its 8-byte prefix")
    magic = int.from_bytes(frame[0:4], "little")
    if magic != FRAME_MAGIC:
        raise FrameError(f"bad magic 0x{magic:08x}, expected 0x{FRAME_MAGIC:08x}")
    size = int.from_bytes(frame[4:8], "little")
    if len(frame) < PREFIX_SIZE + size:
        raise FrameError(f"frame truncated: need {size} payload bytes, have {len(frame) - PREFIX_SIZE}")
    return decode_payload(frame[PREFIX_SIZE : PREFIX_SIZE + size])


class FrameDecoder:
    """Incremental decoder for a byte stream that arrives in arbitrary chunks.

    TCP gives no message boundaries, so frames split across reads and a
    reconnect can drop you mid-frame. `feed()` buffers, and resynchronises by
    scanning for the magic rather than trusting the current offset -- parsing
    from mid-payload yields numbers that look plausible and are wrong.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        #: Frames dropped while resynchronising, for the caller to notice.
        self.resync_count = 0

    def feed(self, chunk: bytes) -> list[EncoderSample]:
        """Add received bytes, return whatever complete samples they finish."""
        self._buffer.extend(chunk)
        samples: list[EncoderSample] = []

        while True:
            start = self._buffer.find(FRAME_MAGIC.to_bytes(4, "little"))
            if start < 0:
                # Keep the last 3 bytes: the magic may straddle this chunk.
                if len(self._buffer) > 3:
                    self.resync_count += 1
                    del self._buffer[: len(self._buffer) - 3]
                return samples
            if start > 0:
                self.resync_count += 1
                del self._buffer[:start]
            if len(self._buffer) < PREFIX_SIZE:
                return samples

            size = int.from_bytes(self._buffer[4:8], "little")
            if size > MAX_PAYLOAD_SIZE:
                # Not a real frame -- a magic-looking byte run. Skip past it.
                self.resync_count += 1
                del self._buffer[:4]
                continue
            if len(self._buffer) < PREFIX_SIZE + size:
                return samples

            payload = bytes(self._buffer[PREFIX_SIZE : PREFIX_SIZE + size])
            del self._buffer[: PREFIX_SIZE + size]
            try:
                samples.append(decode_payload(payload))
            except FrameError:
                self.resync_count += 1
        # unreachable

    @property
    def pending_bytes(self) -> int:
        return len(self._buffer)


class EncoderStream:
    """A live connection to the board encoder daemon.

    Iterating yields samples until the socket closes. The daemon serves one
    client at a time and drops frames rather than buffering them, so a slow
    consumer loses samples instead of receiving stale ones -- correct for
    teleop, and worth knowing if you expected a complete record.
    """

    def __init__(
        self,
        host: str,
        port: int = DEFAULT_PORT,
        *,
        timeout_s: float = 2.0,
        chunk_size: int = 4096,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.chunk_size = chunk_size
        self.socket: socket.socket | None = None
        self.decoder = FrameDecoder()

    def connect(self) -> EncoderStream:
        if self.socket is not None:
            return self
        try:
            self.socket = socket.create_connection(
                (self.host, self.port), timeout=self.timeout_s
            )
        except OSError as exc:
            raise ConnectionError(
                f"could not reach the encoder daemon at {self.host}:{self.port} ({exc}).\n"
                "  Start it with: firmware/encoder_daemon/start_enc_daemon.sh <bus> <port>"
            ) from exc
        return self

    def read_samples(self) -> list[EncoderSample]:
        """Read once and return the samples that completed. May be empty."""
        if self.socket is None:
            raise ConnectionError("not connected; call connect() first")
        chunk = self.socket.recv(self.chunk_size)
        if not chunk:
            raise ConnectionError("encoder daemon closed the connection")
        return self.decoder.feed(chunk)

    def __iter__(self) -> Iterator[EncoderSample]:
        self.connect()
        while True:
            try:
                samples = self.read_samples()
            except ConnectionError:
                return
            yield from samples

    def close(self) -> None:
        if self.socket is not None:
            try:
                self.socket.close()
            finally:
                self.socket = None

    def __enter__(self) -> EncoderStream:
        return self.connect()

    def __exit__(self, *_exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Several encoders from one daemon, as StreamReader look-alikes
# --------------------------------------------------------------------------


class ClockMap:
    """Maps board CLOCK_MONOTONIC stamps onto the host's `time.monotonic()`.

    offset = host arrival - board stamp is the true clock offset plus the
    transport delay, so the smallest offset seen recently is the best estimate
    (it includes only the fastest delivery). A sliding window of per-second
    minima follows slow drift between the two clocks.
    """

    def __init__(self, window_s: float = 10.0) -> None:
        self.window_s = window_s
        self._bins: deque[tuple[int, float]] = deque()   # (host second, min offset)

    def update(self, board_s: float, host_s: float) -> None:
        offset = host_s - board_s
        second = int(host_s)
        if self._bins and self._bins[-1][0] == second:
            if offset < self._bins[-1][1]:
                self._bins[-1] = (second, offset)
        else:
            self._bins.append((second, offset))
        while self._bins and self._bins[0][0] < second - self.window_s:
            self._bins.popleft()

    @property
    def offset_s(self) -> float | None:
        return min(o for _, o in self._bins) if self._bins else None

    def to_host(self, board_s: float) -> float | None:
        offset = self.offset_s
        return None if offset is None else board_s + offset


class DaemonChannel:
    """One encoder of a `DaemonEncoders` connection.

    Duck-types `echo.as5600.StreamReader` (`recent`, `wait_for_stream`,
    `last_errors`, `close`), so code written for the adb path takes it as is.
    Sample times are the board's read times mapped to the host clock, so
    `now - sample.monotonic_s` is the sample's real age.
    """

    def __init__(self, hub: DaemonEncoders, encoder_id: int, history_size: int) -> None:
        self.hub = hub
        self.encoder_id = encoder_id
        self.bus = encoder_id
        self.samples: deque = deque(maxlen=history_size)
        self.errors: deque[str] = deque(maxlen=10)
        self.failed_reads = 0

    def recent(self, count: int) -> list:
        with self.hub.lock:
            return list(self.samples)[-count:]

    def last_errors(self) -> list[str]:
        with self.hub.lock:
            return list(self.errors) + list(self.hub.errors)

    def wait_for_stream(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.recent(1):
                return
            time.sleep(0.01)
        raise RuntimeError(
            f"no valid samples from bus {self.encoder_id} via the encoder daemon within {timeout_s:.1f} s; "
            f"errors={self.last_errors()}. Is that bus in the daemon's --buses, and is an encoder on it?")

    def start(self) -> None:   # the hub runs the connection
        pass

    def close(self) -> None:   # the hub owns the connection
        pass


class DaemonEncoders:
    """All encoders served by one encoder daemon (`enc_daemon --buses ...`).

    A background thread reads the TCP stream and files each valid sample under
    its encoder id (the bus number in `--buses` mode); `channel(bus)` returns a
    StreamReader look-alike for one of them. Failed reads (read_ok=0) are
    counted, not stored, so a dropout shows up as a sample that stops getting
    younger, which the teleop's staleness check already catches.

        with DaemonEncoders("127.0.0.1", 15001) as hub:
            thumb = hub.channel(7)
            thumb.wait_for_stream()
            print(thumb.recent(1))
    """

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, *,
                 history_size: int = 2000, timeout_s: float = 2.0) -> None:
        self.stream = EncoderStream(host, port, timeout_s=timeout_s)
        self.history_size = history_size
        self.clock = ClockMap()
        self.lock = threading.Lock()
        self.errors: deque[str] = deque(maxlen=10)
        self.channels: dict[int, DaemonChannel] = {}
        self.frames = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def channel(self, encoder_id: int) -> DaemonChannel:
        with self.lock:
            if encoder_id not in self.channels:
                self.channels[encoder_id] = DaemonChannel(self, encoder_id, self.history_size)
            return self.channels[encoder_id]

    def start(self) -> DaemonEncoders:
        self.stream.connect()
        self._thread.start()
        return self

    def ingest(self, samples, host_s: float) -> None:
        """File decoded samples; split out so it can be tested without a socket."""
        from echo.as5600 import Sample   # local: as5600 imports nothing from here
        with self.lock:
            for s in samples:
                self.frames += 1
                board_s = s.timestamp_us / 1e6
                self.clock.update(board_s, host_s)
                ch = self.channels.get(s.encoder_id)
                if ch is None:
                    ch = self.channels[s.encoder_id] = DaemonChannel(self, s.encoder_id, self.history_size)
                if not s.valid:
                    ch.failed_reads += 1
                    ch.errors.append(f"bus {s.encoder_id}: read failed (sequence {s.sequence})")
                    continue
                ch.samples.append(Sample(status=s.status, raw=s.raw_counts,
                                         monotonic_s=self.clock.to_host(board_s), board_s=board_s))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                samples = self.stream.read_samples()
            except socket.timeout:
                with self.lock:
                    self.errors.append("encoder daemon sent nothing for 2 s")
                continue
            except (ConnectionError, OSError) as exc:
                if not self._stop.is_set():
                    with self.lock:
                        self.errors.append(f"encoder daemon connection lost: {exc}")
                return
            self.ingest(samples, time.monotonic())

    def close(self) -> None:
        self._stop.set()
        self.stream.close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> DaemonEncoders:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Board-side daemon control (adb), shared by the teleop and the recorders
# --------------------------------------------------------------------------

#: ECHO's board daemon init script, installed by `firmware/board_daemons.sh`.
INIT_SCRIPT = "/etc/init.d/S99z_echo_daemons"


def daemon_buses(config_line: str | None) -> list[int] | None:
    """Buses in an `enc_daemon` line of /data/echo_daemons.conf, or None if it has no --buses."""
    m = re.search(r"--buses\s+([0-9,]+)", config_line or "")
    return None if not m else [int(b) for b in m.group(1).split(",") if b]


def daemon_running(status_line: str) -> bool:
    """True for the init script's "enc_daemon: running (...)", False for "...: not running (...)"."""
    return status_line.split(":", 1)[-1].strip().startswith("running")


def prepare_glove_daemon(adb: list[str], buses, local_port: int, board_port: int, *,
                         hint: str = "", log=print):
    """Make the board encoder daemon serve `buses` on `local_port`; return a status function.

    Checks /data/echo_daemons.conf covers every bus, starts the daemon if it is
    not running, and adb-forwards `local_port` to `board_port`. `adb` is the adb
    invocation as a list, e.g. ["adb"] or ["adb", "-s", SERIAL]. A missing bus
    raises RuntimeError with the command that fixes the board config. The
    returned function reads the daemon's status line, for error messages. The
    daemon serves one client at a time, so nothing here connects to it.
    """
    def board(cmd: str) -> str:
        return subprocess.run([*adb, "shell", cmd], capture_output=True, text=True,
                              timeout=20).stdout.replace("\r", "")
    line = next((l for l in board("cat /data/echo_daemons.conf").splitlines()
                 if l.split()[:1] == ["enc_daemon"]), "")
    configured = daemon_buses(line)
    missing = sorted(set(buses) - set(configured or []))
    if missing:
        raise RuntimeError(
            f"the board encoder daemon is configured for buses {configured} but the glove uses {sorted(buses)}; "
            f"run: firmware/board_daemons.sh set enc_daemon {board_port} --buses "
            f"{','.join(str(b) for b in sorted(set(buses) | set(configured or [])))} --rate-hz 100 --rt-priority 10 "
            f"--status-s 60{hint}")
    if not daemon_running(board(f"{INIT_SCRIPT} status enc_daemon")):
        log("starting the board encoder daemon:", board(f"{INIT_SCRIPT} start enc_daemon").strip())
    subprocess.run([*adb, "forward", f"tcp:{local_port}", f"tcp:{board_port}"], check=True,
                   capture_output=True, timeout=20)
    return lambda: board(f"{INIT_SCRIPT} status enc_daemon").strip()
