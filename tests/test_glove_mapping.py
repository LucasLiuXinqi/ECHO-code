"""Motion mapping must prove identity even for the final encoder."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
import calibrate_glove as glove
from echo.as5600 import Sample


def setup_detection(monkeypatch, values, answers):
    closed = []

    class Reader:
        def __init__(self, bus, **kwargs):
            self.bus = bus

        def start(self):
            pass

        def wait_for_stream(self, **kwargs):
            pass

        def clear(self):
            pass

        def recent(self, count):
            return [Sample(raw=r, status=0x20, monotonic_s=i) for i, r in enumerate(values[self.bus])]

        def close(self):
            closed.append(self.bus)

    monkeypatch.setattr(glove, "StreamReader", Reader)
    monkeypatch.setattr(glove, "show_live_for_duration", lambda *a, **k: None)
    replies = iter(answers)
    monkeypatch.setattr(glove, "read_prompt", lambda *a: next(replies))
    return closed


def detect(buses):
    return glove._detect_moving_bus_once(
        adb_path="adb", buses=buses, address=0x36, period_s=.02,
        joint_name="index_main", detect_s=4, threshold_counts=20,
        live=False, live_interval_s=.2,
    )


def test_final_stationary_encoder_is_not_assigned(monkeypatch):
    closed = setup_detection(monkeypatch, {9: [100, 100, 100]}, ["", "n"])
    with pytest.raises(RuntimeError, match="ambiguous"):
        detect([9])
    assert closed == [9]


def test_motion_through_wrap_identifies_joint(monkeypatch):
    closed = setup_detection(monkeypatch, {8: [4080, 10, 40], 9: [100, 101, 100]}, [""])
    assert detect([8, 9]) == 8
    assert sorted(closed) == [8, 9]


def test_coupled_motion_requires_operator_choice(monkeypatch):
    setup_detection(monkeypatch, {8: [100, 150, 200], 9: [100, 140, 180]}, ["", "n"])
    with pytest.raises(RuntimeError, match="ambiguous"):
        detect([8, 9])


def test_retry_then_quit_does_not_assign_encoder(monkeypatch):
    calls = []

    def fail(**kwargs):
        calls.append(1)
        raise RuntimeError("insufficient motion")

    replies = iter(["", "q"])
    monkeypatch.setattr(glove, "_detect_moving_bus_once", fail)
    monkeypatch.setattr(glove, "read_prompt", lambda *a: next(replies))
    with pytest.raises(KeyboardInterrupt):
        glove.detect_moving_bus(buses=[9])
    assert len(calls) == 2


def test_discovery_filters_absent_mux_channels(monkeypatch):
    def probe(adb, bus, address, **kwargs):
        if bus == 5:
            raise RuntimeError("no reply")
        return Sample(raw=100, status=0x20, monotonic_s=0)

    monkeypatch.setattr(glove, "probe", probe)
    assert glove.discover_encoder_buses("adb", [5, 9, 12], 0x36) == [9, 12]


def test_discovery_blocks_unhealthy_magnet(monkeypatch):
    monkeypatch.setattr(glove, "probe", lambda *a, **k: Sample(raw=100, status=0x10, monotonic_s=0))
    with pytest.raises(RuntimeError, match="magnet"):
        glove.discover_encoder_buses("adb", [9], 0x36)
