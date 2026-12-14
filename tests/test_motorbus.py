"""Tests for the HLS servo protocol.

Framing is verified against packets computed by hand from the protocol
definition. A driver that silently miscomputes a checksum or byte order writes
to the wrong register, and on this hardware that means a tendon pulled into a
hard stop -- so these are checked exactly, byte for byte.

No hardware or pyserial required: the transport is faked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from echo.motorbus import (  # noqa: E402
    ADDR_ACC,
    ADDR_GOAL_POSITION,
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    INST_PING,
    INST_READ,
    INST_WRITE,
    POSITION_MAX,
    ChecksumError,
    Feedback,
    HLSBus,
    NoReplyError,
    PositionLimit,
    build_packet,
    checksum,
)


class FakeSerial:
    """Minimal stand-in for a pyserial port."""

    def __init__(self, to_read: bytes = b"") -> None:
        self.written = bytearray()
        self.buffer = bytearray(to_read)
        self.is_open = True
        self.ack_writes = True

    def reset_input_buffer(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        self.written.extend(data)
        if self.ack_writes and data[4] == INST_WRITE and data[2] != 0xFE:
            self.buffer[:0] = status_packet(data[2], [])
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, count: int = 1) -> bytes:
        taken = bytes(self.buffer[:count])
        del self.buffer[:count]
        return taken

    def close(self) -> None:
        self.is_open = False


def make_bus(to_read: bytes = b"") -> tuple[HLSBus, FakeSerial]:
    bus = HLSBus("/dev/null", dry_run=True)
    fake = FakeSerial(to_read)
    bus.dry_run = False
    bus.serial = fake
    return bus, fake


def status_packet(servo_id: int, data: list[int], error: int = 0) -> bytes:
    length = len(data) + 2
    body = [servo_id, length, error, *data]
    return b"\xff\xff" + bytes(body) + bytes([checksum(body)])


def _last_write_packet(fake: FakeSerial) -> bytes:
    data = bytes(fake.written)
    return data[data.rindex(b"\xff\xff\x01\x0a"):]  # ID 1, LENGTH 10: the position write


# --------------------------------------------------------------------------
# Framing, against hand-computed packets
# --------------------------------------------------------------------------


def test_ping_packet_matches_the_protocol_definition():
    # LENGTH = 0 params + 2 = 2; CHECKSUM = ~(1 + 2 + 1) = 0xFB
    assert build_packet(1, INST_PING) == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])


def test_torque_enable_packet_matches_the_protocol_definition():
    # WRITE 1 byte to address 40: LENGTH = 2 params + 2 = 4
    # CHECKSUM = ~(1 + 4 + 3 + 40 + 1) = ~49 = 0xCE
    packet = build_packet(1, INST_WRITE, [ADDR_TORQUE_ENABLE, 1])
    assert packet == bytes([0xFF, 0xFF, 0x01, 0x04, 0x03, 0x28, 0x01, 0xCE])


def test_read_position_packet_matches_the_protocol_definition():
    # READ 2 bytes from address 56: CHECKSUM = ~(1 + 4 + 2 + 56 + 2) = ~65 = 0xBE
    packet = build_packet(1, INST_READ, [ADDR_PRESENT_POSITION, 2])
    assert packet == bytes([0xFF, 0xFF, 0x01, 0x04, 0x02, 0x38, 0x02, 0xBE])


def test_length_counts_params_plus_two():
    for count in range(0, 8):
        packet = build_packet(3, INST_WRITE, [0] * count)
        assert packet[3] == count + 2


def test_checksum_is_the_complement_of_the_sum():
    assert checksum([1, 2, 1]) == 0xFB
    assert checksum([0]) == 0xFF
    assert checksum([0xFF]) == 0x00


def test_checksum_wraps_to_one_byte():
    # Must not overflow past 8 bits.
    assert 0 <= checksum([0xFF] * 20) <= 0xFF


# --------------------------------------------------------------------------
# Byte order -- the HLS series is little-endian (End = 0)
# --------------------------------------------------------------------------


def test_write_word_sends_low_byte_first():
    bus, fake = make_bus()
    bus.write_word(1, ADDR_GOAL_POSITION, 0x0102)
    # ... ADDR, LOW, HIGH, CHECKSUM
    assert fake.written[-3:-1] == bytes([0x02, 0x01])


def test_read_word_reassembles_low_byte_first():
    bus, _ = make_bus(status_packet(1, [0x02, 0x01]))
    assert bus.read_word(1, ADDR_PRESENT_POSITION) == 0x0102


def test_word_round_trips():
    for value in (0, 1, 255, 256, 2048, 4095, 0xFFFF):
        bus, fake = make_bus()
        bus.write_word(1, ADDR_GOAL_POSITION, value)
        low, high = fake.written[-3], fake.written[-2]
        assert (high << 8) | low == value


# --------------------------------------------------------------------------
# write_position
# --------------------------------------------------------------------------


def test_write_position_is_one_contiguous_write_from_acc():
    """ACC, position, torque and speed must land in a single transaction.

    Split across writes, the servo would briefly act on a new position with a
    stale speed.
    """
    bus, fake = make_bus()
    bus.write_position(1, position=0x0102, speed=0x0304, acc=0x05, torque=0x0607)

    # write_position first asks the model number (a READ), then sends the one write.
    packet = _last_write_packet(fake)
    assert packet[4] == INST_WRITE
    assert packet[5] == ADDR_ACC
    # 8 params (the ACC address + 7 data bytes), so LENGTH = 8 + 2 = 10.
    assert packet[3] == 10
    # acc, pos_lo, pos_hi, torque_lo, torque_hi, speed_lo, speed_hi
    assert list(packet[6:13]) == [0x05, 0x02, 0x01, 0x07, 0x06, 0x04, 0x03]


def test_write_position_returns_the_position_sent():
    bus, _ = make_bus()
    assert bus.write_position(1, 2048) == 2048


def test_write_position_rejects_out_of_range():
    bus, _ = make_bus()
    with pytest.raises(ValueError):
        bus.write_position(1, POSITION_MAX + 1)
    with pytest.raises(ValueError):
        bus.write_position(1, -1)


def test_write_position_refuses_to_leave_the_calibrated_range():
    """Driving past a calibrated endpoint is how a joint hits a hard stop."""
    bus, _ = make_bus()
    limit = PositionLimit(open_position=1000, closed_position=2000)
    bus.write_position(1, 1500, limit=limit)  # inside: fine
    with pytest.raises(ValueError, match="outside the calibrated range"):
        bus.write_position(1, 2500, limit=limit)


def test_position_limit_handles_a_reversed_joint():
    # open > closed when the servo counts down as the joint closes.
    limit = PositionLimit(open_position=3896, closed_position=1411)
    assert limit.low == 1411
    assert limit.high == 3896
    assert limit.clamp(1000) == 1411
    assert limit.clamp(5000) == 3896
    assert limit.contains(2000) is True
    assert limit.contains(500) is False


# --------------------------------------------------------------------------
# Reply parsing
# --------------------------------------------------------------------------


def test_reads_a_well_formed_status_packet():
    bus, _ = make_bus(status_packet(2, [0x10, 0x20]))
    assert bus.read_bytes(2, ADDR_PRESENT_POSITION, 2) == [0x10, 0x20]


def test_resynchronises_past_leading_noise():
    """A previous timeout can leave a partial frame in the buffer."""
    noise = b"\x00\x13\xff\x07"
    bus, _ = make_bus(noise + status_packet(1, [0x05, 0x00]))
    assert bus.read_word(1, ADDR_PRESENT_POSITION) == 5


def test_rejects_a_corrupt_checksum():
    good = bytearray(status_packet(1, [0x05, 0x00]))
    good[-1] ^= 0xFF
    bus, _ = make_bus(bytes(good))
    bus.retries = 0
    with pytest.raises(ChecksumError):
        bus.read_word(1, ADDR_PRESENT_POSITION)


def test_rejects_a_reply_from_the_wrong_servo():
    bus, _ = make_bus(status_packet(9, [0x05, 0x00]))
    bus.retries = 0
    with pytest.raises(NoReplyError):
        bus.read_word(1, ADDR_PRESENT_POSITION)


def test_joint_switch_consumes_previous_motor_write_ack():
    bus, fake = make_bus(status_packet(2, []))
    bus.retries = 0
    bus.enable_torque(3, False)
    assert bus.ping(2) is True
    assert fake.buffer == b""


def test_skips_delayed_reply_from_previous_motor():
    bus, _ = make_bus(status_packet(3, []) + status_packet(2, []))
    bus.retries = 0
    assert bus.ping(2) is True
    assert len(bus.sent_packets) == 1


def test_skips_delayed_write_ack_before_readback():
    bus, _ = make_bus(status_packet(2, []) + status_packet(2, [0x10, 0x20]))
    bus.retries = 0
    assert bus.read_word(2, ADDR_PRESENT_POSITION) == 0x2010
    assert len(bus.sent_packets) == 1


def test_missing_write_ack_raises_without_retransmitting():
    bus, fake = make_bus()
    fake.ack_writes = False
    bus.timeout_s = 0.001
    bus.retries = 3
    with pytest.raises(NoReplyError):
        bus.enable_torque(3, False)
    assert len(bus.sent_packets) == 1


def test_broadcast_write_does_not_wait_for_ack():
    bus, _ = make_bus()
    bus.enable_torque(0xFE, False)
    assert len(bus.sent_packets) == 1


def test_raises_when_nothing_replies():
    bus, _ = make_bus(b"")
    bus.retries = 0
    bus.timeout_s = 0.001
    with pytest.raises(NoReplyError):
        bus.read_word(1, ADDR_PRESENT_POSITION)


def test_ping_returns_false_instead_of_raising():
    bus, _ = make_bus(b"")
    bus.retries = 0
    bus.timeout_s = 0.001
    assert bus.ping(1) is False


def test_ping_returns_true_on_reply():
    bus, _ = make_bus(status_packet(1, []))
    assert bus.ping(1) is True


def test_retries_a_corrupt_reply_then_succeeds():
    """Current inrush corrupts replies; one bad frame should not fail a sweep."""
    corrupt = bytearray(status_packet(1, [0x05, 0x00]))
    corrupt[-1] ^= 0xFF
    bus, _ = make_bus(bytes(corrupt) + status_packet(1, [0x05, 0x00]))
    bus.retries = 1
    assert bus.read_word(1, ADDR_PRESENT_POSITION) == 5


# --------------------------------------------------------------------------
# Signed values
# --------------------------------------------------------------------------


def test_negative_speed_uses_sign_magnitude_not_twos_complement():
    """Two's complement would read as a huge positive speed."""
    bus, _ = make_bus(status_packet(1, [100, 0x80]))  # magnitude 100, sign bit set
    from echo.motorbus import ADDR_PRESENT_SPEED

    assert bus.read_word(1, ADDR_PRESENT_SPEED) == 0x8064
    bus2, _ = make_bus(status_packet(1, [100, 0x80]))
    assert bus2.read_position(1) == -100


# --------------------------------------------------------------------------
# Bulk feedback
# --------------------------------------------------------------------------


def test_feedback_reads_the_whole_block_in_one_transaction():
    # PRESENT_POSITION(56) .. PRESENT_CURRENT+1(70) inclusive = 15 bytes
    data = [0] * 15
    data[0], data[1] = 0x00, 0x08          # position = 2048
    data[62 - 56] = 120                     # voltage = 12.0 V
    data[63 - 56] = 41                      # temperature
    data[66 - 56] = 1                       # moving
    data[69 - 56], data[70 - 56] = 0xF4, 0x01  # current = 500 mA

    bus, fake = make_bus(status_packet(1, data))
    result = bus.feedback(1)

    assert isinstance(result, Feedback)
    assert result.position == 2048
    assert result.voltage_v == pytest.approx(12.0)
    assert result.temperature_c == 41
    assert result.moving is True
    assert result.current_ma == 500
    # One request, not seven.
    assert fake.written.count(0xFF) >= 2
    assert len(bus.sent_packets) == 1


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def test_dry_run_builds_packets_without_a_port():
    bus = HLSBus("/dev/does-not-exist", dry_run=True)
    bus.write_position(1, 2048, speed=100)
    bus.enable_torque(1, True)
    assert len(bus.sent_packets) == 2
    assert bus.sent_packets[0].startswith(b"\xff\xff")


def test_scan_reports_only_servos_that_answer():
    bus = HLSBus("/dev/null", dry_run=True)
    assert bus.scan(range(1, 4)) == [1, 2, 3]  # dry run acknowledges everything


def test_write_position_sends_zero_goal_torque_to_an_sts_servo():
    # The STS3215 (model 777 = 0x0309) keeps a move time at address 44, where HLS keeps the current cap.
    bus, fake = make_bus(status_packet(1, [0x09, 0x03]) + status_packet(1, []))
    bus.write_position(1, 2048, speed=100, acc=10, torque=500)
    assert bus.model_number(1) == 777 and bus.is_sts(1)
    assert list(_last_write_packet(fake)[6:13]) == [10, 0x00, 0x08, 0x00, 0x00, 100, 0x00]


def test_write_position_keeps_goal_torque_for_an_hls_servo():
    # The HLS3930M reports 4106 = 0x100A.
    bus, fake = make_bus(status_packet(1, [0x0A, 0x10]) + status_packet(1, []))
    bus.write_position(1, 2048, speed=100, acc=10, torque=500)
    assert not bus.is_sts(1)
    assert list(_last_write_packet(fake)[9:11]) == [500 & 0xFF, 500 >> 8]


def test_write_position_sends_zero_goal_torque_to_an_sts3235():
    # The STS3235 (model 2057 = 0x0809, per LeRobot PR 4898) is STS-family: word 44 is a move time.
    bus, fake = make_bus(status_packet(1, [0x09, 0x08]) + status_packet(1, []))
    bus.write_position(1, 2048, speed=100, acc=10, torque=250)
    assert bus.model_number(1) == 2057 and bus.is_sts(1)
    assert list(_last_write_packet(fake)[9:11]) == [0, 0]


def test_write_position_refuses_a_current_cap_for_an_unknown_model():
    bus, fake = make_bus(status_packet(1, [0x01, 0x10]) + status_packet(1, []))
    with pytest.raises(ValueError, match="model 4097"):
        bus.write_position(1, 2048, torque=250)
    bus.write_position(1, 2048, torque=0)   # no cap asked: word 44 = 0 is safe on both families


def test_write_position_keeps_goal_torque_when_the_model_cannot_be_read():
    bus, fake = make_bus()
    bus.write_position(1, 2048, torque=500)
    assert list(_last_write_packet(fake)[9:11]) == [500 & 0xFF, 500 >> 8]
    assert 1 not in bus._models  # the failure is not cached
