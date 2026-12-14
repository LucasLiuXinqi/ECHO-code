"""Host-side reader for the board IMU daemon (`firmware/imu_daemon`).

The daemon owns the LSM6DSV, batches accelerometer, gyroscope and the chip
timestamp in the hardware FIFO and serves one frame per sample over TCP. It
sends raw LSBs and raw clock ticks; this module turns them into units and
keeps every raw field, because the unit conversion and the chip-to-board clock
mapping are things we want to be able to redo offline from a recording.

Frame types (same UMI3 framing and msgpack fixmap as the encoder daemon):

    9   sample      1=stream 2=type 3=sequence 4=timestamp_us(provisional)
                    100=chip_ticks 101=read_us 102=word_index 103=words_in_read
                    104..106=gx gy gz  107..109=ax ay az  110=temp_raw
                    (int16 sent as uint16 two's complement)
    11  sample flags, only when non-zero: 3=sequence 111=flags 112=tag_cnt
    10  info, 1 Hz: 100=who_am_i 101=ctrl1 102=ctrl2 103=ctrl3 104=ctrl6
                    105=ctrl7 106=ctrl8 107=ctrl9 108=fifo_ctrl3 109=fifo_ctrl4
                    110=freq_fine
    12  counters, 1 Hz: 111=overruns 112=i2c_errors 113=fifo_max_words
                    114=parity_errors

Flags: bit0 FIFO overrun latched, bit1 gyro word missing, bit2 accel word
missing, bit3 chip_ticks extrapolated (timestamp word missing), bit4 I2C
error during the read that delivered this sample.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass, field
from typing import Iterator

FRAME_MAGIC = 0x33494D55
PREFIX_SIZE = 8
MAX_PAYLOAD_SIZE = 1024
DEFAULT_PORT = 9002

MSG_SAMPLE = 9
MSG_INFO = 10
MSG_FLAGS = 11
MSG_COUNTERS = 12

#: ST lsm6dsv_reg.c conversions (verified 2026-10-15).
#: Chip timestamp and ODR share one oscillator: exactly 192 ticks per 240 Hz sample
#: (measured), so the counter runs at 46080 Hz nominal, i.e. 21.70 us, not the
#: 21.75 us ST rounds to in lsm6dsv_reg.c.
TICK_NS = 1e9 / 46080.0
TEMP_LSB_PER_C = 256.0
TEMP_OFFSET_C = 25.0
ACCEL_MG_PER_LSB = {0x0: 0.061, 0x1: 0.122, 0x2: 0.244, 0x3: 0.488}  # CTRL8 FS_XL code
GYRO_MDPS_PER_LSB = {0x0: 4.375, 0x1: 8.75, 0x2: 17.5, 0x3: 35.0, 0x4: 70.0, 0xC: 140.0}  # CTRL6 FS_G code
ODR_HZ = {0x6: 120.0, 0x7: 240.0, 0x8: 480.0, 0x9: 960.0}
#: INTERNAL_FREQ_FINE correction, matches the vendor firmware log
#: ("INTERNAL_FREQ_FINE=-14 -> freq_scale=0.98180").
FREQ_FINE_STEP = 0.0013
STANDARD_GRAVITY = 9.80665
DEG = 3.141592653589793 / 180.0

FLAG_OVERRUN = 0x01
FLAG_GY_MISSING = 0x02
FLAG_XL_MISSING = 0x04
FLAG_TS_EXTRAPOLATED = 0x08
FLAG_I2C_ERROR = 0x10


class FrameError(ValueError):
    """A frame could not be decoded."""


@dataclass(frozen=True)
class ChipInfo:
    """Register readback the daemon repeats every second."""

    sequence: int
    timestamp_us: int
    who_am_i: int
    ctrl1: int
    ctrl2: int
    ctrl3: int
    ctrl6: int
    ctrl7: int
    ctrl8: int
    ctrl9: int
    fifo_ctrl3: int
    fifo_ctrl4: int
    freq_fine: int  # signed

    @property
    def accel_fs_code(self) -> int:
        return self.ctrl8 & 0x03

    @property
    def gyro_fs_code(self) -> int:
        return self.ctrl6 & 0x0F

    @property
    def accel_m_s2_per_lsb(self) -> float:
        return ACCEL_MG_PER_LSB[self.accel_fs_code] * 1e-3 * STANDARD_GRAVITY

    @property
    def gyro_rad_s_per_lsb(self) -> float:
        return GYRO_MDPS_PER_LSB[self.gyro_fs_code] * 1e-3 * DEG

    @property
    def odr_nominal_hz(self) -> float:
        return ODR_HZ[self.ctrl1 & 0x0F]

    @property
    def freq_scale(self) -> float:
        """True ODR and timestamp rate = nominal * freq_scale."""
        return 1.0 + FREQ_FINE_STEP * self.freq_fine

    @property
    def tick_ns(self) -> float:
        """Chip timestamp tick in true nanoseconds."""
        return TICK_NS / self.freq_scale

    def as_dict(self) -> dict:
        return dict(
            who_am_i=self.who_am_i, ctrl1=self.ctrl1, ctrl2=self.ctrl2, ctrl3=self.ctrl3, ctrl6=self.ctrl6,
            ctrl7=self.ctrl7, ctrl8=self.ctrl8, ctrl9=self.ctrl9, fifo_ctrl3=self.fifo_ctrl3,
            fifo_ctrl4=self.fifo_ctrl4, freq_fine=self.freq_fine, odr_nominal_hz=self.odr_nominal_hz,
            freq_scale=self.freq_scale, accel_m_s2_per_lsb=self.accel_m_s2_per_lsb,
            gyro_rad_s_per_lsb=self.gyro_rad_s_per_lsb, tick_ns=self.tick_ns,
        )


@dataclass(frozen=True)
class Counters:
    sequence: int
    overruns: int
    i2c_errors: int
    fifo_max_words: int
    parity_errors: int


@dataclass(frozen=True)
class ImuSample:
    """One FIFO slot: gyro and accel taken at the same chip time."""

    stream_id: int
    sequence: int
    timestamp_us: int  # provisional board time from the daemon
    chip_ticks: int
    read_us: int
    word_index: int
    words_in_read: int
    gyro_raw: tuple[int, int, int]
    accel_raw: tuple[int, int, int]
    temp_raw: int
    flags: int = 0
    tag_cnt: int = 0
    info: ChipInfo | None = field(default=None, compare=False)
    #: The frame bytes exactly as received (sample frame, plus its flags frame
    #: when one followed), so a recorder can archive the original payload.
    raw: bytes = field(default=b"", compare=False, repr=False)

    @property
    def complete(self) -> bool:
        return not self.flags & (FLAG_GY_MISSING | FLAG_XL_MISSING)

    def gyro_rad_s(self) -> tuple[float, float, float] | None:
        if self.info is None:
            return None
        k = self.info.gyro_rad_s_per_lsb
        return tuple(v * k for v in self.gyro_raw)  # type: ignore[return-value]

    def accel_m_s2(self) -> tuple[float, float, float] | None:
        if self.info is None:
            return None
        k = self.info.accel_m_s2_per_lsb
        return tuple(v * k for v in self.accel_raw)  # type: ignore[return-value]

    @property
    def temperature_c(self) -> float:
        return self.temp_raw / TEMP_LSB_PER_C + TEMP_OFFSET_C


def _decode_uint(data: bytes, offset: int) -> tuple[int, int]:
    if offset >= len(data):
        raise FrameError("payload ended mid-value")
    marker = data[offset]
    if marker <= 0x7F:
        return marker, offset + 1
    widths = {0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}
    if marker not in widths:
        raise FrameError(f"unsupported msgpack marker 0x{marker:02x} at byte {offset}")
    start = offset + 1
    end = start + widths[marker]
    if end > len(data):
        raise FrameError(f"payload ended mid-value at byte {offset}")
    return int.from_bytes(data[start:end], "big"), end


def decode_map(payload: bytes) -> dict[int, int]:
    if not payload or payload[0] & 0xF0 != 0x80:
        raise FrameError("payload is not a msgpack fixmap")
    fields: dict[int, int] = {}
    offset = 1
    for _ in range(payload[0] & 0x0F):
        key, offset = _decode_uint(payload, offset)
        value, offset = _decode_uint(payload, offset)
        fields[key] = value
    return fields


def _i16(value: int) -> int:
    return value - 0x10000 if value & 0x8000 else value


def _i8(value: int) -> int:
    return value - 0x100 if value & 0x80 else value


class ImuDecoder:
    """Incremental decoder: feed bytes, get samples with info and flags attached."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.resync_count = 0
        self.info: ChipInfo | None = None
        self.counters: Counters | None = None
        self.frames_by_type: dict[int, int] = {}
        self._pending: ImuSample | None = None
        #: Info and counter frames in arrival order, (type, raw frame, fields),
        #: for a recorder that archives them; drain with `take_events()`.
        self.events: list[tuple[int, bytes, dict[int, int]]] = []

    def _handle(self, fields: dict[int, int], frame: bytes) -> list[ImuSample]:
        kind = fields.get(2)
        self.frames_by_type[kind] = self.frames_by_type.get(kind, 0) + 1  # type: ignore[index]
        out: list[ImuSample] = []
        if kind == MSG_SAMPLE:
            # A flags frame, if any, follows its sample immediately: hold one.
            if self._pending is not None:
                out.append(self._pending)
            self._pending = ImuSample(
                stream_id=fields.get(1, 0), sequence=fields[3], timestamp_us=fields[4],
                chip_ticks=fields[100], read_us=fields[101], word_index=fields[102], words_in_read=fields[103],
                gyro_raw=(_i16(fields[104]), _i16(fields[105]), _i16(fields[106])),
                accel_raw=(_i16(fields[107]), _i16(fields[108]), _i16(fields[109])),
                temp_raw=_i16(fields[110]), info=self.info, raw=frame,
            )
        elif kind == MSG_FLAGS:
            if self._pending is not None and self._pending.sequence == fields[3]:
                p = self._pending
                self._pending = ImuSample(**{**p.__dict__, "flags": fields[111], "tag_cnt": fields[112], "raw": p.raw + frame})
        elif kind == MSG_INFO:
            self.info = ChipInfo(
                sequence=fields[3], timestamp_us=fields[4], who_am_i=fields[100], ctrl1=fields[101],
                ctrl2=fields[102], ctrl3=fields[103], ctrl6=fields[104], ctrl7=fields[105], ctrl8=fields[106],
                ctrl9=fields[107], fifo_ctrl3=fields[108], fifo_ctrl4=fields[109], freq_fine=_i8(fields[110]),
            )
            self.events.append((kind, frame, fields))
        elif kind == MSG_COUNTERS:
            self.counters = Counters(fields[3], fields[111], fields[112], fields[113], fields[114])
            self.events.append((kind, frame, fields))
        else:
            raise FrameError(f"unknown message type {kind}")
        return out

    def take_events(self) -> list[tuple[int, bytes, dict[int, int]]]:
        events, self.events = self.events, []
        return events

    def feed(self, chunk: bytes) -> list[ImuSample]:
        self._buffer.extend(chunk)
        samples: list[ImuSample] = []
        while True:
            start = self._buffer.find(FRAME_MAGIC.to_bytes(4, "little"))
            if start < 0:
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
                self.resync_count += 1
                del self._buffer[:4]
                continue
            if len(self._buffer) < PREFIX_SIZE + size:
                return samples
            frame = bytes(self._buffer[: PREFIX_SIZE + size])
            del self._buffer[: PREFIX_SIZE + size]
            try:
                samples.extend(self._handle(decode_map(frame[PREFIX_SIZE:]), frame))
            except (FrameError, KeyError):
                self.resync_count += 1

    def flush(self) -> list[ImuSample]:
        """Return the sample held back waiting for a possible flags frame."""
        if self._pending is None:
            return []
        p, self._pending = self._pending, None
        return [p]


def _mp_uint(value: int) -> bytes:
    if value < 0:
        raise ValueError("unsigned only")
    if value <= 0x7F:
        return bytes([value])
    for marker, width in ((0xCC, 1), (0xCD, 2), (0xCE, 4), (0xCF, 8)):
        if value < 1 << (8 * width):
            return bytes([marker]) + value.to_bytes(width, "big")
    raise ValueError("too large")


def encode_frame(fields: dict[int, int]) -> bytes:
    """Build one wire frame exactly as the daemon does (fixmap, minimal uints)."""
    if not 0 < len(fields) <= 15:
        raise ValueError("fixmap holds 1..15 entries")
    body = bytes([0x80 | len(fields)]) + b"".join(_mp_uint(k) + _mp_uint(v) for k, v in fields.items())
    return FRAME_MAGIC.to_bytes(4, "little") + len(body).to_bytes(4, "little") + body


def encode_sample(sequence: int, timestamp_us: int, chip_ticks: int, read_us: int, word_index: int, words_in_read: int,
                  gyro_raw: tuple[int, int, int], accel_raw: tuple[int, int, int], temp_raw: int = 0,
                  flags: int = 0, tag_cnt: int = 0, stream_id: int = 14700) -> bytes:
    u16 = lambda v: v & 0xFFFF
    frame = encode_frame({1: stream_id, 2: MSG_SAMPLE, 3: sequence, 4: timestamp_us, 100: chip_ticks, 101: read_us,
                          102: word_index, 103: words_in_read, 104: u16(gyro_raw[0]), 105: u16(gyro_raw[1]),
                          106: u16(gyro_raw[2]), 107: u16(accel_raw[0]), 108: u16(accel_raw[1]), 109: u16(accel_raw[2]),
                          110: u16(temp_raw)})
    if flags:
        frame += encode_frame({1: stream_id, 2: MSG_FLAGS, 3: sequence, 111: flags, 112: tag_cnt})
    return frame


def encode_info(sequence: int, timestamp_us: int, *, odr_code: int = 0x7, gyro_fs_code: int = 0x4, accel_fs_code: int = 0x2,
                freq_fine: int = -14, stream_id: int = 14700) -> bytes:
    return encode_frame({1: stream_id, 2: MSG_INFO, 3: sequence, 4: timestamp_us, 100: 0x70, 101: odr_code, 102: odr_code,
                         103: 0x44, 104: gyro_fs_code | (2 << 4), 105: 0x01, 106: accel_fs_code, 107: 0x00,
                         108: odr_code | (odr_code << 4), 109: 0x56, 110: freq_fine & 0xFF})


def encode_counters(sequence: int, overruns: int = 0, i2c_errors: int = 0, fifo_max_words: int = 0,
                    parity_errors: int = 0, stream_id: int = 14700) -> bytes:
    return encode_frame({1: stream_id, 2: MSG_COUNTERS, 3: sequence, 111: overruns, 112: i2c_errors,
                         113: fifo_max_words, 114: parity_errors})


class ImuStream:
    """A live connection to the IMU daemon; iterating yields samples."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, *, timeout_s: float = 2.0, chunk_size: int = 8192) -> None:
        self.host, self.port, self.timeout_s, self.chunk_size = host, port, timeout_s, chunk_size
        self.socket: socket.socket | None = None
        self.decoder = ImuDecoder()

    def connect(self) -> ImuStream:
        if self.socket is None:
            try:
                self.socket = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            except OSError as exc:
                raise ConnectionError(f"could not reach the IMU daemon at {self.host}:{self.port} ({exc})") from exc
        return self

    def read_samples(self) -> list[ImuSample]:
        if self.socket is None:
            raise ConnectionError("not connected")
        chunk = self.socket.recv(self.chunk_size)
        if not chunk:
            raise ConnectionError("IMU daemon closed the connection")
        return self.decoder.feed(chunk)

    def __iter__(self) -> Iterator[ImuSample]:
        self.connect()
        while True:
            try:
                yield from self.read_samples()
            except ConnectionError:
                yield from self.decoder.flush()
                return

    def close(self) -> None:
        if self.socket is not None:
            try:
                self.socket.close()
            finally:
                self.socket = None

    def __enter__(self) -> ImuStream:
        return self.connect()

    def __exit__(self, *_exc: object) -> None:
        self.close()
