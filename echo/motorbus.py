"""Feetech HLS-series serial bus servo driver.

A clean-room implementation of the FEETECH serial protocol for the HLS family
(for example HLS3930M and HLS3915M). Written against the published protocol and the
HLS memory table so ECHO has no dependency on a vendor sample file.
The current ECHO hand uses 3x HLS3930M and 2x HLS3915M; the family list above
describes driver support, not the installed motor inventory.

Protocol summary
----------------
Instruction packet::

    0xFF 0xFF  ID  LENGTH  INSTRUCTION  [ADDR]  [PARAMS...]  CHECKSUM

    LENGTH   = len(params) + 2, counting the address byte as a param
    CHECKSUM = ~(ID + LENGTH + INSTRUCTION + ADDR + sum(params)) & 0xFF

Status packet::

    0xFF 0xFF  ID  LENGTH  ERROR  [DATA...]  CHECKSUM

    LENGTH   = len(data) + 2

Multi-byte values are little-endian on this series (low byte first).

Safety
------
These servos drive tendons and can pull a finger into a hard stop hard enough to
break it. Accordingly:

* `write_position` requires an explicit position; there is no "go home" default.
* `PositionLimit` clamps commands to a calibrated range when one is supplied,
  and clamping is reported rather than silent.
* `dry_run=True` builds and logs packets without opening a port.
* Torque is left disabled until `enable_torque` is called explicitly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

try:
    import serial  # type: ignore
except ImportError:  # pragma: no cover - exercised only without pyserial
    serial = None  # type: ignore


# --------------------------------------------------------------------------
# Protocol constants
# --------------------------------------------------------------------------

HEADER = b"\xff\xff"
BROADCAST_ID = 0xFE

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_REG_WRITE = 0x04
INST_REG_ACTION = 0x05
INST_RECOVERY = 0x06
INST_RESET = 0x0A
INST_CAL = 0x0B
INST_SYNC_READ = 0x82
INST_SYNC_WRITE = 0x83

# HLS memory table. These addresses are specific to the HLS series -- the SCS
# and SMS/STS families differ, and using their maps here would write garbage to
# the wrong registers.
#
# EEPROM, read-only
ADDR_MODEL = 3
# EEPROM, read/write
ADDR_ID = 5
ADDR_BAUD_RATE = 6
ADDR_SECOND_ID = 7
ADDR_MIN_ANGLE_LIMIT = 9
ADDR_MAX_ANGLE_LIMIT = 11
ADDR_CW_DEAD = 26
ADDR_CCW_DEAD = 27
ADDR_OFS = 31
ADDR_MODE = 33
# SRAM, read/write
ADDR_TORQUE_ENABLE = 40
ADDR_ACC = 41
ADDR_GOAL_POSITION = 42
ADDR_GOAL_TORQUE = 44
ADDR_GOAL_SPEED = 46
ADDR_TORQUE_LIMIT = 48
ADDR_LOCK = 55
# SRAM, read-only
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_SPEED = 58
ADDR_PRESENT_LOAD = 60
ADDR_PRESENT_VOLTAGE = 62
ADDR_PRESENT_TEMPERATURE = 63
ADDR_MOVING = 66
ADDR_PRESENT_CURRENT = 69

#: 12-bit absolute encoder inside the servo.
POSITION_MIN = 0
POSITION_MAX = 4095

MODE_SERVO = 0
MODE_WHEEL = 1
MODE_CURRENT = 2

#: Model numbers (register 3) of servos from the SMS/STS family. Their memory
#: table matches the HLS table everywhere this driver touches it, except that
#: the word at 44 is a move time, not a goal torque: `write_position` must send
#: 0 there or the servo gets a motion profile instead of a current cap.
#: 777 is the STS3215 (read from the spare fitted on 2026-10-23). 2057 is the
#: STS3235 as reported by LeRobot PR 4898 and rustypot PR 158 (not Feetech's
#: own documentation): read it from the unit before it drives the thumb.
STS_MODEL_NUMBERS = frozenset({777, 2057})

#: HLS-family model numbers read from our servos: HLS3930M 4106, HLS3915M 5130.
#: A servo in neither set is refused a nonzero current cap (`write_position`),
#: since word 44 means a cap on one family and a move time on the other.
HLS_MODEL_NUMBERS = frozenset({4106, 5130})

DEFAULT_BAUD = 1_000_000


class MotorBusError(RuntimeError):
    """Base class for bus failures."""


class NoReplyError(MotorBusError):
    """The servo did not answer. Usually wiring, ID, baud, or power."""


class ChecksumError(MotorBusError):
    """A reply arrived but was corrupt. Often electrical noise from current inrush."""


@dataclass(frozen=True)
class PositionLimit:
    """Calibrated travel for one joint. Commands outside it are clamped."""

    open_position: int
    closed_position: int

    @property
    def low(self) -> int:
        return min(self.open_position, self.closed_position)

    @property
    def high(self) -> int:
        return max(self.open_position, self.closed_position)

    def clamp(self, position: int) -> int:
        return max(self.low, min(self.high, position))

    def contains(self, position: int) -> bool:
        return self.low <= position <= self.high


@dataclass
class Feedback:
    """One read of a servo's live state."""

    position: int
    speed: int
    load: int
    voltage_v: float
    temperature_c: int
    moving: bool
    current_ma: int


def checksum(payload: Sequence[int]) -> int:
    """~(sum of everything after the header, excluding the checksum) & 0xFF."""
    return (~sum(payload)) & 0xFF


def _split_word(value: int) -> tuple[int, int]:
    """Little-endian: (low, high). The HLS series sets End=0."""
    value &= 0xFFFF
    return value & 0xFF, (value >> 8) & 0xFF


def _join_word(low: int, high: int) -> int:
    return ((high & 0xFF) << 8) | (low & 0xFF)


def _encode_signed(value: int) -> int:
    """Sign-magnitude with bit 15 as the sign, as this protocol expects.

    Two's complement would be interpreted as a huge positive value.
    """
    if value < 0:
        return (-value & 0x7FFF) | (1 << 15)
    return value & 0x7FFF


def _decode_signed(raw: int) -> int:
    magnitude = raw & 0x7FFF
    return -magnitude if raw & (1 << 15) else magnitude


def build_packet(servo_id: int, instruction: int, params: Sequence[int] = ()) -> bytes:
    """Frame one instruction packet.

    LENGTH counts the parameters plus the instruction and checksum bytes.
    """
    params = list(params)
    length = len(params) + 2
    body = [servo_id, length, instruction, *params]
    return HEADER + bytes(body) + bytes([checksum(body)])


class HLSBus:
    """A half-duplex serial bus carrying one or more HLS servos.

    Every servo shares one pair of wires, so reads and writes are serialized and
    a reply must be consumed before the next command goes out.

        with HLSBus("/dev/ttyUSB0") as bus:
            bus.enable_torque(1, True)
            bus.write_position(1, 2048, speed=240, acc=40, torque=500)
            print(bus.read_position(1))
    """

    def __init__(
        self,
        port: str,
        baud: int = DEFAULT_BAUD,
        timeout_s: float = 0.05,
        dry_run: bool = False,
        retries: int = 2,
    ) -> None:
        self.port_name = port
        self.baud = baud
        self.timeout_s = timeout_s
        self.dry_run = dry_run
        self.retries = retries
        self.sent_packets: list[bytes] = []
        self.serial = None
        #: servo id -> model number, read once on first use.
        self._models: dict[int, int] = {}

        if dry_run:
            return
        if serial is None:
            raise MotorBusError(
                "pyserial is required to talk to the motor bus. "
                "Install it with 'pip install pyserial', or pass dry_run=True."
            )
        self.serial = serial.Serial(port=port, baudrate=baud, timeout=timeout_s)

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if self.serial is not None and self.serial.is_open:
            self.serial.close()

    def __enter__(self) -> HLSBus:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- transport ---------------------------------------------------------

    def _write(self, packet: bytes) -> None:
        self.sent_packets.append(packet)
        if self.dry_run:
            return
        assert self.serial is not None
        self.serial.reset_input_buffer()
        self.serial.write(packet)
        self.serial.flush()

    def _read_status(self, servo_id: int, data_len: int) -> list[int]:
        """Read a matching status packet, consuming unrelated delayed replies."""
        if self.dry_run:
            return [0] * data_len
        assert self.serial is not None

        # Resynchronise on the 0xFF 0xFF header: a previous timeout can leave a
        # partial frame in the buffer, and parsing from mid-packet yields
        # plausible-looking nonsense.
        deadline = time.monotonic() + max(self.timeout_s, 0.05) * 4
        while time.monotonic() < deadline:
            window = b""
            while time.monotonic() < deadline:
                byte = self.serial.read(1)
                if not byte:
                    continue
                window = (window + byte)[-2:]
                if window == HEADER:
                    break
            else:
                break

            head = self.serial.read(3)  # id, length, error
            if len(head) != 3:
                raise NoReplyError(f"truncated reply from servo {servo_id}")
            reply_id, length, error = head
            if length < 2:
                raise MotorBusError(f"invalid status length {length} from servo {reply_id}")
            # Consume the complete frame before deciding whether it belongs to
            # this request. A late write ACK otherwise poisons the next read.
            tail = self.serial.read(length - 1)  # data + checksum
            if len(tail) != length - 1:
                raise NoReplyError(f"truncated payload from servo {reply_id}")
            data, received = tail[:-1], tail[-1]
            expected = checksum([reply_id, length, error, *data])
            if received != expected:
                raise ChecksumError(
                    f"bad checksum from servo {reply_id}: got 0x{received:02x}, "
                    f"expected 0x{expected:02x}"
                )
            if reply_id != servo_id and servo_id != BROADCAST_ID:
                continue
            if length != data_len + 2:
                continue
            self.last_error = error
            return list(data)
        raise NoReplyError(f"no matching reply from servo {servo_id} on {self.port_name}")

    def _transact(self, servo_id: int, instruction: int, params: Sequence[int], data_len: int):
        """Send, then read a reply, retrying on corruption but never on a write."""
        last_exc: Exception | None = None
        for _attempt in range(self.retries + 1):
            try:
                self._write(build_packet(servo_id, instruction, params))
                return self._read_status(servo_id, data_len)
            except (NoReplyError, ChecksumError) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    # -- register access ---------------------------------------------------

    def read_bytes(self, servo_id: int, address: int, count: int) -> list[int]:
        return self._transact(servo_id, INST_READ, [address, count], count)

    def read_byte(self, servo_id: int, address: int) -> int:
        return self.read_bytes(servo_id, address, 1)[0]

    def read_word(self, servo_id: int, address: int) -> int:
        low, high = self.read_bytes(servo_id, address, 2)
        return _join_word(low, high)

    def write_bytes(self, servo_id: int, address: int, values: Sequence[int]) -> None:
        """Write once and consume its ACK before another bus transaction.

        Unicast writes require status acknowledgements, as on the current hand.
        Broadcast writes do not reply. A failed write is never retransmitted.
        """
        self._write(build_packet(servo_id, INST_WRITE, [address, *values]))
        if servo_id != BROADCAST_ID:
            self._read_status(servo_id, 0)

    def write_byte(self, servo_id: int, address: int, value: int) -> None:
        self.write_bytes(servo_id, address, [value & 0xFF])

    def write_word(self, servo_id: int, address: int, value: int) -> None:
        self.write_bytes(servo_id, address, list(_split_word(value)))

    # -- servo operations --------------------------------------------------

    def ping(self, servo_id: int) -> bool:
        """True if the servo answers. Use this before commanding motion."""
        try:
            self._transact(servo_id, INST_PING, [], 0)
            return True
        except MotorBusError:
            return False

    def enable_torque(self, servo_id: int, enable: bool) -> None:
        self.write_byte(servo_id, ADDR_TORQUE_ENABLE, 1 if enable else 0)

    def set_mode(self, servo_id: int, mode: int) -> None:
        self.write_byte(servo_id, ADDR_MODE, mode)

    def model_number(self, servo_id: int) -> int | None:
        """The servo's model number (register 3), cached after the first read.

        None in dry run, where nothing can be read.
        """
        if self.dry_run:
            return None
        if servo_id not in self._models:
            self._models[servo_id] = self.read_word(servo_id, ADDR_MODEL)
        return self._models[servo_id]

    def is_sts(self, servo_id: int) -> bool:
        """True when the servo is from the SMS/STS family (see STS_MODEL_NUMBERS)."""
        return self.model_number(servo_id) in STS_MODEL_NUMBERS

    def write_position(
        self,
        servo_id: int,
        position: int,
        speed: int = 0,
        acc: int = 0,
        torque: int = 0,
        limit: PositionLimit | None = None,
    ) -> int:
        """Command a goal position. Returns the position actually sent.

        ACC, GOAL_POSITION, GOAL_TORQUE and GOAL_SPEED are contiguous, so this
        is a single write starting at ACC -- the servo then applies all four
        atomically rather than briefly acting on a new position with a stale
        speed.

        `torque` is the per-move current cap (GOAL_TORQUE). Setting it too low
        lets the motor pull a joint closed and then lack the torque to pull it
        back open, which reads as a stuck joint. On an STS-family servo the
        same word is a move time, so 0 is sent instead and the cap is ignored.
        A model in neither STS_MODEL_NUMBERS nor HLS_MODEL_NUMBERS raises
        ValueError rather than guess what word 44 means to it.
        """
        if torque:
            try:
                model = self.model_number(servo_id)
            except MotorBusError:
                # Model unreadable: keep the caller's cap. Not cached, so the
                # next command asks again.
                model = None
            if model in STS_MODEL_NUMBERS:
                torque = 0
            elif model is not None and model not in HLS_MODEL_NUMBERS:
                raise ValueError(
                    f"servo {servo_id} reports model {model}, in neither STS_MODEL_NUMBERS nor "
                    "HLS_MODEL_NUMBERS (echo/motorbus.py); word 44 is a current cap on HLS and a move "
                    "time on STS. Add the model to the right set before driving it."
                )
        if limit is not None:
            clamped = limit.clamp(position)
            if clamped != position:
                raise ValueError(
                    f"position {position} is outside the calibrated range for servo "
                    f"{servo_id} ({limit.low}..{limit.high}). Refusing to drive the "
                    "joint into a hard stop; recalibrate if the range is wrong."
                )
            position = clamped
        elif not POSITION_MIN <= position <= POSITION_MAX:
            raise ValueError(
                f"position {position} outside {POSITION_MIN}..{POSITION_MAX}"
            )

        pos_low, pos_high = _split_word(_encode_signed(position))
        torque_low, torque_high = _split_word(torque)
        speed_low, speed_high = _split_word(speed)
        self.write_bytes(
            servo_id,
            ADDR_ACC,
            [acc & 0xFF, pos_low, pos_high, torque_low, torque_high, speed_low, speed_high],
        )
        return position

    def read_position(self, servo_id: int) -> int:
        return _decode_signed(self.read_word(servo_id, ADDR_PRESENT_POSITION))

    def read_pos_speed(self, servo_id: int) -> tuple[int, int]:
        """Read position and speed in one 4-byte transaction.

        PRESENT_POSITION and PRESENT_SPEED are adjacent. Interactive jogging
        polls this continuously, so it reads both rather than paying two
        round-trips or pulling the whole feedback block.
        """
        data = self.read_bytes(servo_id, ADDR_PRESENT_POSITION, 4)
        position = _decode_signed(_join_word(data[0], data[1]))
        speed = _decode_signed(_join_word(data[2], data[3]))
        return position, speed

    def read_current_ma(self, servo_id: int) -> int:
        return _decode_signed(self.read_word(servo_id, ADDR_PRESENT_CURRENT))

    def read_temperature_c(self, servo_id: int) -> int:
        return self.read_byte(servo_id, ADDR_PRESENT_TEMPERATURE)

    def read_voltage_v(self, servo_id: int) -> float:
        return self.read_byte(servo_id, ADDR_PRESENT_VOLTAGE) / 10.0

    def is_moving(self, servo_id: int) -> bool:
        return bool(self.read_byte(servo_id, ADDR_MOVING))

    def set_torque_limit(self, servo_id: int, limit: int) -> None:
        self.write_word(servo_id, ADDR_TORQUE_LIMIT, limit)

    def feedback(self, servo_id: int) -> Feedback:
        """Read the whole live block in one transaction.

        PRESENT_POSITION..PRESENT_CURRENT is contiguous, so this costs one
        round-trip instead of seven -- which matters inside a sweep loop.
        """
        span = ADDR_PRESENT_CURRENT + 2 - ADDR_PRESENT_POSITION
        data = self.read_bytes(servo_id, ADDR_PRESENT_POSITION, span)

        def word(address: int) -> int:
            offset = address - ADDR_PRESENT_POSITION
            return _join_word(data[offset], data[offset + 1])

        def byte(address: int) -> int:
            return data[address - ADDR_PRESENT_POSITION]

        return Feedback(
            position=_decode_signed(word(ADDR_PRESENT_POSITION)),
            speed=_decode_signed(word(ADDR_PRESENT_SPEED)),
            load=_decode_signed(word(ADDR_PRESENT_LOAD)),
            voltage_v=byte(ADDR_PRESENT_VOLTAGE) / 10.0,
            temperature_c=byte(ADDR_PRESENT_TEMPERATURE),
            moving=bool(byte(ADDR_MOVING)),
            current_ma=_decode_signed(word(ADDR_PRESENT_CURRENT)),
        )

    def scan(self, ids: Sequence[int] = range(1, 21)) -> list[int]:
        """Return the IDs that answer. Useful when the wiring is unknown."""
        return [servo_id for servo_id in ids if self.ping(servo_id)]
