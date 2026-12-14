"""Tests for the hardware-independent parts of calibration.

These cover the angle math and the config merge. Anything needing an encoder or
a motor is not tested here -- run the diagnostics against real hardware for that.

    python3 -m pytest tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# repo root for `echo`, calibration/ for the stage scripts under test
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "calibration"))

from echo.as5600 import (  # noqa: E402
    COUNTS_PER_REV,
    CaptureResult,
    Sample,
    magnet_healthy,
    normalize,
    shortest_delta_counts,
    status_text,
    trimmed_average,
    unwrapped_range_counts,
)
from echo.config import load_yaml, write_yaml  # noqa: E402
from calibrate_glove import merge_and_write, parse_bus_list, parse_mapping  # noqa: E402


# --------------------------------------------------------------------------
# Angle math
# --------------------------------------------------------------------------


def test_shortest_delta_takes_the_short_way():
    assert shortest_delta_counts(100, 50) == 50
    assert shortest_delta_counts(50, 100) == -50


def test_shortest_delta_wraps_across_zero():
    # 4090 -> 10 is +16 counts forward, not -4080 backward.
    assert shortest_delta_counts(10, 4090) == 16
    assert shortest_delta_counts(4090, 10) == -16


def test_shortest_delta_at_the_half_turn_boundary():
    half = COUNTS_PER_REV // 2
    assert shortest_delta_counts(half, 0) == half
    assert shortest_delta_counts(half + 1, 0) == -(half - 1)


def test_normalize_maps_open_and_closed_to_endpoints():
    assert normalize(1000, open_raw=1000, closed_raw=2000) == 0.0
    assert normalize(2000, open_raw=1000, closed_raw=2000) == 1.0
    assert normalize(1500, open_raw=1000, closed_raw=2000) == pytest.approx(0.5)


def test_normalize_handles_a_joint_that_crosses_zero():
    # Travel runs 4000 -> 100, i.e. through the wrap point.
    assert normalize(4000, open_raw=4000, closed_raw=100) == 0.0
    assert normalize(100, open_raw=4000, closed_raw=100) == 1.0
    assert normalize(4048, open_raw=4000, closed_raw=100) == pytest.approx(0.24, abs=0.01)


def test_normalize_clamps_outside_the_calibrated_span():
    assert normalize(900, open_raw=1000, closed_raw=2000) == 0.0
    assert normalize(2500, open_raw=1000, closed_raw=2000) == 1.0


def test_normalize_rejects_a_zero_span():
    with pytest.raises(ValueError):
        normalize(1000, open_raw=1000, closed_raw=1000)


def test_normalize_handles_a_reversed_joint():
    # Encoder counts down as the joint closes.
    assert normalize(2000, open_raw=2000, closed_raw=1000) == 0.0
    assert normalize(1000, open_raw=2000, closed_raw=1000) == 1.0
    assert normalize(1500, open_raw=2000, closed_raw=1000) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Sample statistics
# --------------------------------------------------------------------------


def test_trimmed_average_discards_outliers():
    values = [100] * 20 + [4000, 0]
    assert trimmed_average(values) == pytest.approx(100, abs=1)


def test_trimmed_average_rejects_empty_input():
    with pytest.raises(RuntimeError):
        trimmed_average([])


def test_unwrapped_range_accumulates_travel_through_zero():
    samples = [Sample(status=0x20, raw=raw, monotonic_s=0.0) for raw in (4080, 4090, 5, 20)]
    # 4080 -> 20 is 36 counts of continuous motion, not a 4000-count jump.
    assert unwrapped_range_counts(samples) == 36


def test_unwrapped_range_of_a_stationary_encoder_is_zero():
    samples = [Sample(status=0x20, raw=2000, monotonic_s=0.0) for _ in range(10)]
    assert unwrapped_range_counts(samples) == 0


# --------------------------------------------------------------------------
# Magnet status decoding
# --------------------------------------------------------------------------


def test_magnet_healthy_only_when_detected_and_in_range():
    assert magnet_healthy(0x20) is True       # MD set, no ML/MH
    assert magnet_healthy(0x00) is False      # nothing detected
    assert magnet_healthy(0x20 | 0x10) is False   # too weak
    assert magnet_healthy(0x20 | 0x08) is False   # too strong


def test_status_text_names_the_fault():
    assert status_text(0x20) == "MD"
    assert "no-mag" in status_text(0x00)
    assert "low" in status_text(0x30)
    assert "high" in status_text(0x28)


def test_capture_result_reports_jitter_as_peak_to_peak():
    samples = [Sample(status=0x20, raw=raw, monotonic_s=0.0) for raw in (1000, 1004, 1002)]
    result = CaptureResult.from_samples(samples)
    assert result.jitter_counts == 4
    assert result.magnet_detected is True
    assert result.samples == 3


def test_capture_result_flags_a_bad_magnet():
    samples = [Sample(status=0x00, raw=1000, monotonic_s=0.0)]
    assert CaptureResult.from_samples(samples).magnet_detected is False


# --------------------------------------------------------------------------
# Config merge -- the bug the upstream shell wrapper existed to work around
# --------------------------------------------------------------------------


def _joint(name: str, bus: int) -> dict:
    return {"name": name, "bus": bus, "open_raw": 100, "closed_raw": 200}


def test_merge_preserves_joints_that_were_not_recalibrated(tmp_path):
    path = tmp_path / "endpoints.yaml"
    write_yaml(
        path,
        {
            "encoders": {"thumb": _joint("thumb", 5), "index_tip": _joint("index_tip", 6)},
            "mapping": [{"name": "thumb", "bus": 5}, {"name": "index_tip", "bus": 6}],
        },
    )

    recalibrated, preserved = merge_and_write(
        path, {"created_utc": "now"}, {"index_tip": _joint("index_tip", 7)}, [("index_tip", 7)]
    )

    assert recalibrated == ["index_tip"]
    assert preserved == ["thumb"]
    data = load_yaml(path)
    assert set(data["encoders"]) == {"thumb", "index_tip"}
    assert data["encoders"]["index_tip"]["bus"] == 7   # updated
    assert data["encoders"]["thumb"]["bus"] == 5       # untouched


def test_merge_keeps_the_previous_joint_order(tmp_path):
    path = tmp_path / "endpoints.yaml"
    names = ["thumb", "index_tip", "index_main"]
    write_yaml(
        path,
        {
            "encoders": {n: _joint(n, i + 5) for i, n in enumerate(names)},
            "mapping": [{"name": n, "bus": i + 5} for i, n in enumerate(names)],
        },
    )

    merge_and_write(path, {"created_utc": "now"}, {"thumb": _joint("thumb", 5)}, [("thumb", 5)])

    assert list(load_yaml(path)["encoders"]) == names


def test_merge_appends_a_newly_added_joint(tmp_path):
    path = tmp_path / "endpoints.yaml"
    write_yaml(
        path,
        {"encoders": {"thumb": _joint("thumb", 5)}, "mapping": [{"name": "thumb", "bus": 5}]},
    )

    merge_and_write(
        path, {"created_utc": "now"}, {"ring_tip": _joint("ring_tip", 9)}, [("ring_tip", 9)]
    )

    assert list(load_yaml(path)["encoders"]) == ["thumb", "ring_tip"]


def test_merge_writes_a_fresh_file_when_none_exists(tmp_path):
    path = tmp_path / "new" / "endpoints.yaml"
    recalibrated, preserved = merge_and_write(
        path, {"created_utc": "now"}, {"thumb": _joint("thumb", 5)}, [("thumb", 5)]
    )
    assert recalibrated == ["thumb"]
    assert preserved == []
    assert load_yaml(path)["encoders"]["thumb"]["bus"] == 5


def test_merge_replaces_a_corrupt_existing_file(tmp_path):
    path = tmp_path / "endpoints.yaml"
    path.write_text("not: {a: valid, encoders: block\n", encoding="utf-8")
    # Should not raise -- a damaged file must not block recalibration.
    merge_and_write(path, {"created_utc": "now"}, {"thumb": _joint("thumb", 5)}, [("thumb", 5)])
    assert "thumb" in load_yaml(path)["encoders"]


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------


def test_parse_mapping_reads_joint_bus_pairs():
    assert parse_mapping("thumb:5,index_tip:6") == [("thumb", 5), ("index_tip", 6)]


def test_parse_mapping_rejects_duplicate_buses():
    # Two joints on one bus is physically impossible: the AS5600 address is fixed.
    with pytest.raises(Exception):
        parse_mapping("thumb:5,index_tip:5")


def test_parse_mapping_rejects_duplicate_joints():
    with pytest.raises(Exception):
        parse_mapping("thumb:5,thumb:6")


def test_parse_mapping_rejects_a_missing_bus():
    with pytest.raises(Exception):
        parse_mapping("thumb")


def test_parse_bus_list_accepts_decimal_and_hex():
    assert parse_bus_list("5,6,0x0a") == [5, 6, 10]
