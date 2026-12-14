"""Tests for the board encoder daemon's wire format.

Frames are built here by hand from the format documented in
`firmware/encoder_daemon/enc_daemon.c`, the same way test_motorbus.py checks
servo packets: an independent construction, not a round-trip through the code
under test. A decoder that silently mis-parses returns joint angles that look
plausible and are wrong, which is worse than a crash.

No board and no network: the socket is faked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from echo.encoder_stream import (  # noqa: E402
    FRAME_MAGIC,
    MESSAGE_TYPE_ENCODER,
    EncoderSample,
    EncoderStream,
    FrameDecoder,
    FrameError,
    decode_frame,
    decode_payload,
)


def mp_uint(value: int) -> bytes:
    """Minimal-width msgpack uint, mirroring mp_append_uint() in the daemon."""
    if value <= 0x7F:
        return bytes([value])
    if value <= 0xFF:
        return bytes([0xCC, value])
    if value <= 0xFFFF:
        return bytes([0xCD]) + value.to_bytes(2, "big")
    if value <= 0xFFFFFFFF:
        return bytes([0xCE]) + value.to_bytes(4, "big")
    return bytes([0xCF]) + value.to_bytes(8, "big")


def make_payload(
    *,
    stream_id: int = 14600,
    sequence: int = 1,
    timestamp_us: int = 1_000_000,
    encoder_id: int = 0,
    raw_counts: int = 2048,
    status: int = 0x20,
    read_ok: int = 1,
) -> bytes:
    """An 8-entry fixmap, exactly as the daemon lays it out."""
    body = bytes([0x80 | 8])
    for key, value in (
        (1, stream_id),
        (2, MESSAGE_TYPE_ENCODER),
        (3, sequence),
        (4, timestamp_us),
        (100, encoder_id),
        (101, raw_counts),
        (102, status),
        (103, read_ok),
    ):
        body += mp_uint(key) + mp_uint(value)
    return body


def make_frame(**kwargs) -> bytes:
    payload = make_payload(**kwargs)
    return (
        FRAME_MAGIC.to_bytes(4, "little")
        + len(payload).to_bytes(4, "little")
        + payload
    )


# --- frame format -----------------------------------------------------------


def test_magic_is_umi3_little_endian():
    assert FRAME_MAGIC.to_bytes(4, "little") == b"UMI3"


def test_decodes_a_frame_the_daemon_would_send():
    sample = decode_frame(make_frame(sequence=42, raw_counts=1234, timestamp_us=99))
    assert sample == EncoderSample(
        stream_id=14600,
        sequence=42,
        timestamp_us=99,
        encoder_id=0,
        raw_counts=1234,
        status=0x20,
        read_ok=True,
    )


def test_every_msgpack_width_round_trips():
    """The daemon picks the narrowest encoding, so all five paths occur."""
    for value in (0x7F, 0xFF, 0xFFFF, 0xFFFFFFFF, 0x1_0000_0000):
        sample = decode_frame(make_frame(timestamp_us=value))
        assert sample.timestamp_us == value


def test_angle_matches_the_raw_count():
    sample = decode_frame(make_frame(raw_counts=1024))
    assert sample.angle_rad == pytest.approx(3.14159265 / 2, abs=1e-6)


def test_bad_magic_is_rejected():
    frame = bytearray(make_frame())
    frame[0] ^= 0xFF
    with pytest.raises(FrameError, match="bad magic"):
        decode_frame(bytes(frame))


def test_truncated_frame_is_rejected():
    with pytest.raises(FrameError, match="truncated"):
        decode_frame(make_frame()[:-4])


def test_wrong_message_type_names_the_problem():
    """Point the daemon at the wrong port and this is what you get."""
    payload = bytearray(make_payload())
    payload[payload.index(bytes([2, MESSAGE_TYPE_ENCODER])) + 1] = 14  # IMU stream
    with pytest.raises(FrameError, match="different stream"):
        decode_payload(bytes(payload))


def test_unsupported_msgpack_type_is_rejected_not_guessed():
    payload = make_payload()[:-1] + b"\xc3"  # msgpack `true`
    with pytest.raises(FrameError, match="unsupported msgpack marker"):
        decode_payload(payload)


# --- read failures ----------------------------------------------------------


def test_failed_i2c_read_is_flagged_invalid():
    sample = decode_frame(make_frame(raw_counts=0xFFFF, status=0xFF, read_ok=0))
    assert sample.read_ok is False
    assert sample.valid is False
    assert sample.magnet_ok is False


def test_magnet_health_is_reported_from_status():
    assert decode_frame(make_frame(status=0x20)).magnet_ok is True
    assert decode_frame(make_frame(status=0x30)).magnet_ok is False  # too far
    assert decode_frame(make_frame(status=0x28)).magnet_ok is False  # too close
    assert decode_frame(make_frame(status=0x00)).magnet_ok is False  # no magnet


def test_status_text_is_human_readable():
    assert decode_frame(make_frame(status=0x20)).status_text == "MD"
    assert "no-mag" in decode_frame(make_frame(status=0x00)).status_text


# --- incremental decoding ---------------------------------------------------


def test_frames_split_across_reads_are_reassembled():
    stream = make_frame(sequence=1) + make_frame(sequence=2)
    decoder = FrameDecoder()
    got: list[EncoderSample] = []
    for index in range(0, len(stream), 3):  # arbitrary chunk boundaries
        got.extend(decoder.feed(stream[index : index + 3]))
    assert [s.sequence for s in got] == [1, 2]
    assert decoder.pending_bytes == 0


def test_several_frames_in_one_read():
    decoder = FrameDecoder()
    stream = b"".join(make_frame(sequence=n) for n in range(5))
    assert [s.sequence for s in decoder.feed(stream)] == [0, 1, 2, 3, 4]


def test_resyncs_after_joining_mid_frame():
    """Connecting to a running daemon lands you at an arbitrary byte."""
    decoder = FrameDecoder()
    partial = make_frame(sequence=1)[9:]  # start mid-payload
    samples = decoder.feed(partial + make_frame(sequence=2))
    assert [s.sequence for s in samples] == [2]
    assert decoder.resync_count >= 1


def test_garbage_between_frames_does_not_desync_the_stream():
    decoder = FrameDecoder()
    stream = make_frame(sequence=1) + b"\x00garbage\xff" + make_frame(sequence=2)
    assert [s.sequence for s in decoder.feed(stream)] == [1, 2]


def test_magic_split_across_a_chunk_boundary_is_not_lost():
    decoder = FrameDecoder()
    frame = make_frame(sequence=7)
    assert decoder.feed(frame[:2]) == []
    assert [s.sequence for s in decoder.feed(frame[2:])] == [7]


def test_absurd_length_is_skipped_rather_than_buffered_forever():
    """A magic-looking byte run must not wedge the decoder."""
    decoder = FrameDecoder()
    bogus = FRAME_MAGIC.to_bytes(4, "little") + (10**6).to_bytes(4, "little")
    samples = decoder.feed(bogus + make_frame(sequence=3))
    assert [s.sequence for s in samples] == [3]


# --- the socket layer -------------------------------------------------------


class FakeSocket:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)
        self.closed = False

    def recv(self, _size: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""

    def close(self) -> None:
        self.closed = True


def test_iteration_yields_samples_until_the_daemon_hangs_up():
    stream = EncoderStream("board", 9001)
    stream.socket = FakeSocket([make_frame(sequence=1), make_frame(sequence=2), b""])
    assert [s.sequence for s in stream] == [1, 2]


def test_context_manager_closes_the_socket():
    stream = EncoderStream("board", 9001)
    fake = FakeSocket([])
    stream.socket = fake
    with stream:
        pass
    assert fake.closed is True


def test_unreachable_daemon_says_how_to_start_it():
    stream = EncoderStream("192.0.2.1", 9001, timeout_s=0.01)  # TEST-NET-1
    with pytest.raises(ConnectionError, match="start_enc_daemon.sh"):
        stream.connect()


def test_direction_state_classifies_calibrated_mirrored_and_unknown_readings():
    from echo.as5600 import direction_state
    o, c = 2380, 3269   # ring_main glove encoder, 2026-10-23
    assert [direction_state(r, o, c) for r in (2381, 828, 3268, 2936, 1160, 2754, 2980)] == \
        ['CAL', 'MIRROR', 'CAL', 'CAL', 'MIRROR', 'CAL', 'CAL']
    assert direction_state(2000, o, c) == '?'
    assert direction_state(2320, o, c) == 'CAL'          # inside the 8 % margin past open
    assert direction_state(3269, 3269, 2380) == 'CAL'    # endpoints in either order
    assert direction_state(100, 4000, 200) == '?'        # range straddling zero overlaps its mirror


def test_none_of_todays_glove_ranges_overlap_their_mirror():
    from echo.as5600 import direction_state
    glove = {'thumb': (3816, 3357), 'index_tip': (3490, 2276), 'index_main': (3329, 2482),
             'ring_tip': (2650, 3842), 'ring_main': (2380, 3269)}
    for name, (o, c) in glove.items():
        for f in (0, .25, .5, .75, 1):
            raw = round(o + f * (c - o))
            assert direction_state(raw, o, c) == 'CAL', name
            assert direction_state(4095 - raw, o, c) == 'MIRROR', name


# --- several encoders from one daemon (glove) ---------------------------------


def test_clock_map_takes_the_fastest_delivery_and_follows_drift():
    from echo.encoder_stream import ClockMap
    clock = ClockMap(window_s=10)
    for i, delay in enumerate((.004, .001, .003, .002)):
        clock.update(board_s=100 + i * .01, host_s=5000 + i * .01 + delay)
    assert clock.offset_s == pytest.approx(4900 + .001)
    assert clock.to_host(100.5) == pytest.approx(5000.501)
    # 20 s later the board clock has drifted by 2 ms; the old minimum leaves the window.
    for i in range(50):
        clock.update(board_s=120 + i * .01, host_s=5020 + i * .01 + .003)
    assert clock.offset_s == pytest.approx(4900 + .003)


def test_daemon_hub_files_frames_by_bus_and_counts_failed_reads():
    from echo.encoder_stream import DaemonEncoders, FrameDecoder
    hub = DaemonEncoders('127.0.0.1', 1)
    data = b''.join(make_frame(encoder_id=bus, sequence=7, timestamp_us=2_000_000, raw_counts=1000 + bus,
                               status=0x67) for bus in (6, 7, 8, 9, 10))
    data += make_frame(encoder_id=8, sequence=8, timestamp_us=2_010_000, raw_counts=0xFFFF, status=0xFF, read_ok=0)
    hub.ingest(FrameDecoder().feed(data), host_s=50.0)
    for bus in (6, 7, 9, 10):
        (sample,) = hub.channel(bus).recent(5)
        assert sample.raw == 1000 + bus and sample.status == 0x67
        assert sample.monotonic_s == pytest.approx(50.0)   # board time mapped to host time
    ring = hub.channel(8)
    assert [s.raw for s in ring.recent(5)] == [1008]       # the failed read is not stored
    assert ring.failed_reads == 1 and 'read failed' in ring.last_errors()[-1]
    assert hub.frames == 6


def test_daemon_channel_wait_names_the_bus_when_nothing_arrives():
    from echo.encoder_stream import DaemonEncoders
    hub = DaemonEncoders('127.0.0.1', 1)
    with pytest.raises(RuntimeError, match='bus 11'):
        hub.channel(11).wait_for_stream(timeout_s=.05)
