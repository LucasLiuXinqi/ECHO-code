"""Timestamp integrity at the MCAP-to-SLAM boundary (no device required)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "visio_to_stereo", Path(__file__).resolve().parents[1] / "data_collection/visio_to_stereo.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def frame(ns, path):
    return dict(timestamp_ns=ns, path=path)


def test_pair_uses_both_sequence_and_time_and_keeps_original_times():
    left = {10: frame(1000, "l10"), 11: frame(2000, "l11"), 12: frame(3000, "l12")}
    right = {10: frame(1007, "r10"), 11: frame(2500, "r11"), 13: frame(3000, "r13")}
    pairs, rejected = adapter.pair_frames(left, right, 10)
    assert pairs == [dict(sequence=10, timestamp_ns=1000, right_timestamp_ns=1007,
                          skew_ns=7, left="l10", right="r10")]
    assert rejected == [11]


@pytest.mark.parametrize("seq,ns", [(9, 200), (10, 200), (11, 100), (11, 99)])
def test_restarts_duplicates_and_regressions_are_not_silently_sorted(seq, ns):
    with pytest.raises(ValueError, match="split recording"):
        adapter.check_order((10, 100), seq, ns)


def test_sequence_wrap_is_distinct_from_device_clock_reset():
    assert adapter.check_order((2**32 - 1, 100), 0, 200) == 0
    assert adapter.check_order((10, 100), 13, 200) == 2


def test_pair_order_is_capture_time_not_wrapped_sequence():
    frames = {2**32 - 1: frame(100, "a"), 0: frame(200, "b")}
    pairs, _ = adapter.pair_frames(frames, frames, 0)
    assert [p["timestamp_ns"] for p in pairs] == [100, 200]
