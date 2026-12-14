"""Tests for stage-3 table reduction and the motor config helpers.

The sweep itself needs hardware; the reduction from raw observations to a
lookup table does not, and that is where a silent error becomes a bad table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# repo root for `echo`, calibration/ for the stage scripts under test
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "calibration"))

from calibrate_lookup import (  # noqa: E402
    Observation,
    analyze,
    median_table,
    normalize,
    thumb_pose_for,
    unwrap_from_open,
)
from echo.config import write_yaml  # noqa: E402
from echo.motorconfig import (  # noqa: E402
    MotorConfigError,
    find_motor,
    load_motor_config,
    param,
    position_limit,
    resolve_port,
)


def make_obs(**kwargs) -> Observation:
    defaults = dict(
        index=0,
        repeat=0,
        direction="closing",
        p_cmd=0.0,
        motor_cmd=1000,
        motor_read=1000,
        encoder_raw=500,
        encoder_unwrapped=500,
        p_read=0.0,
        q=0.0,
        temperature_c=35,
        current_ma=100,
        load=10,
        voltage_v=12.0,
        timestamp="now",
        encoder_status=0x20,
        motor_error=0,
        valid=True,
        reject_reason="",
    )
    defaults.update(kwargs)
    return Observation(**defaults)


# --------------------------------------------------------------------------
# Unwrapping and normalization
# --------------------------------------------------------------------------


def test_unwrap_keeps_a_continuous_axis_across_zero():
    # Open at 4050; a reading of 30 is 4076 on the continuous axis, not 30.
    assert unwrap_from_open(30, 4050) == 4050 + 76


def test_unwrap_is_identity_at_the_open_point():
    assert unwrap_from_open(2000, 2000) == 2000


def test_normalize_spans_endpoints():
    assert normalize(1000, 1000, 2000) == 0.0
    assert normalize(2000, 1000, 2000) == 1.0
    assert normalize(1500, 1000, 2000) == pytest.approx(0.5)


def test_normalize_is_not_clamped_here():
    """Stage 3 keeps out-of-range values so they can be rejected explicitly."""
    assert normalize(2500, 1000, 2000) == pytest.approx(1.5)


def test_normalize_rejects_identical_endpoints():
    with pytest.raises(RuntimeError):
        normalize(5, 10, 10)


# --------------------------------------------------------------------------
# Table reduction
# --------------------------------------------------------------------------


def test_median_table_reduces_repeats_to_one_row_per_point():
    observations = [
        make_obs(index=i, repeat=r, q=i / 4, p_read=i / 4)
        for i in range(5)
        for r in range(3)
    ]
    table, warnings = median_table(observations, "closing", 5)
    assert len(table) == 5
    assert all(row["samples"] == 3 for row in table)
    assert warnings == []


def test_median_table_ignores_rejected_observations():
    observations = [
        make_obs(index=0, repeat=0, q=0.0, p_read=0.0),
        make_obs(index=0, repeat=1, q=9.9, p_read=9.9, valid=False, reject_reason="q_out_of_range"),
    ]
    table, _ = median_table(observations, "closing", 1)
    assert table[0]["samples"] == 1
    assert table[0]["q"] == 0.0


def test_median_table_warns_when_a_point_has_nothing_valid():
    observations = [make_obs(index=0, q=0.0, valid=False, reject_reason="encoder_no_magnet")]
    table, warnings = median_table(observations, "closing", 1)
    assert table == []
    assert any("no valid observations" in w for w in warnings)


def test_median_table_warns_on_non_monotonic_q():
    """q must increase for interpolation to be well defined."""
    observations = [
        make_obs(index=0, q=0.0, p_read=0.0),
        make_obs(index=1, q=0.5, p_read=0.5),
        make_obs(index=2, q=0.5, p_read=1.0),  # flat -> ambiguous
    ]
    _table, warnings = median_table(observations, "closing", 3)
    assert any("non-monotonic" in w for w in warnings)


def test_median_table_sorts_by_q_not_by_index():
    observations = [
        make_obs(index=0, q=0.9, p_read=0.9),
        make_obs(index=1, q=0.1, p_read=0.1),
    ]
    table, _ = median_table(observations, "closing", 2)
    assert [row["q"] for row in table] == [0.1, 0.9]


def test_median_table_separates_directions():
    """Hysteresis means closing and opening are different curves."""
    observations = [
        make_obs(index=0, direction="closing", q=0.10, p_read=0.5),
        make_obs(index=0, direction="opening", q=0.20, p_read=0.5),
    ]
    closing, _ = median_table(observations, "closing", 1)
    opening, _ = median_table(observations, "opening", 1)
    assert closing[0]["q"] == 0.10
    assert opening[0]["q"] == 0.20


# --------------------------------------------------------------------------
# Quality analysis
# --------------------------------------------------------------------------


def test_analyze_counts_and_groups_reject_reasons():
    observations = [
        make_obs(index=0),
        make_obs(index=1, valid=False, reject_reason="q_out_of_range"),
        make_obs(index=2, valid=False, reject_reason="q_out_of_range"),
        make_obs(index=3, valid=False, reject_reason="encoder_no_magnet"),
    ]
    quality = analyze(observations)
    assert quality["total_observations"] == 4
    assert quality["valid_observations"] == 1
    assert quality["invalid_reasons"]["q_out_of_range"] == 2
    assert quality["invalid_reasons"]["encoder_no_magnet"] == 1


def test_analyze_reports_correlation_for_a_clean_sweep():
    observations = [make_obs(index=i, q=i / 10, p_read=i / 10) for i in range(11)]
    directions = analyze(observations)["directions"]
    assert directions["closing"]["correlation"] == pytest.approx(1.0)


def test_analyze_handles_a_direction_with_no_valid_rows():
    quality = analyze([make_obs(valid=False, reject_reason="x")])
    assert quality["directions"]["opening"]["valid"] == 0


# --------------------------------------------------------------------------
# Sweep clearance
# --------------------------------------------------------------------------


def test_thumb_pose_depends_on_the_finger_being_swept():
    assert thumb_pose_for("index_tip") == "CLOSED"
    assert thumb_pose_for("index_main") == "CLOSED"
    assert thumb_pose_for("ring_tip") == "OPEN"
    assert thumb_pose_for("thumb") is None


# --------------------------------------------------------------------------
# Motor config
# --------------------------------------------------------------------------


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "motors.yaml"
    write_yaml(
        path,
        {
            "serial": {"port": "/dev/ttyUSB0", "baud": 1000000},
            "defaults": {"speed": 240, "current_limit": 350},
            "motors": [
                {
                    "name": "thumb",
                    "servo_id": 3,
                    "motor_open_position": 1779,
                    "motor_closed_position": 2274,
                },
                {
                    "name": "index_tip",
                    "servo_id": 5,
                    "current_limit": 300,
                    "motor_open_position": 3896,
                    "motor_closed_position": 1411,
                },
            ],
        },
    )
    return path


def test_param_prefers_the_per_motor_value(config_file):
    cfg, _ = load_motor_config(config_file)
    assert param(cfg, find_motor(cfg, name="index_tip"), "current_limit") == 300


def test_param_falls_back_to_defaults(config_file):
    cfg, _ = load_motor_config(config_file)
    assert param(cfg, find_motor(cfg, name="thumb"), "current_limit") == 350
    assert param(cfg, find_motor(cfg, name="thumb"), "speed") == 240


def test_param_raises_when_unset_and_undefaulted(config_file):
    cfg, _ = load_motor_config(config_file)
    with pytest.raises(MotorConfigError):
        param(cfg, find_motor(cfg, name="thumb"), "nonexistent_field")


def test_find_motor_rejects_an_unknown_name(config_file):
    cfg, _ = load_motor_config(config_file)
    with pytest.raises(MotorConfigError, match="expected one motor"):
        find_motor(cfg, name="pinky")


def test_position_limit_orders_a_reversed_joint(config_file):
    cfg, _ = load_motor_config(config_file)
    limit = position_limit(find_motor(cfg, name="index_tip"))
    assert (limit.low, limit.high) == (1411, 3896)
    assert limit.open_position == 3896


def test_position_limit_requires_stage_two(tmp_path):
    path = tmp_path / "motors.yaml"
    write_yaml(path, {"motors": [{"name": "thumb", "servo_id": 1}]})
    cfg, _ = load_motor_config(path)
    with pytest.raises(MotorConfigError, match="run calibrate_motors"):
        position_limit(find_motor(cfg, name="thumb"))


def test_missing_config_names_the_example_to_copy(tmp_path):
    with pytest.raises(MotorConfigError, match="cp "):
        load_motor_config(tmp_path / "absent.yaml")


def test_placeholder_port_is_rejected():
    """The example ships an obviously fake serial path; it must not be used."""
    cfg = {"serial": {"port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_XXXXXXXXXX-if00"}}
    with pytest.raises(MotorConfigError, match="placeholder"):
        resolve_port(cfg)


# -- loaded pass ------------------------------------------------------------


def test_analyze_reports_only_the_requested_passes():
    obs = [make_obs(direction="loaded", index=i, p_read=i / 2, q=i / 2) for i in range(3)]
    quality = analyze(obs, passes=("loaded",))
    assert set(quality["directions"]) == {"loaded"}
    assert quality["directions"]["loaded"]["valid"] == 3


def test_loaded_pass_writes_to_its_own_folder(tmp_path, monkeypatch):
    import calibrate_lookup as cl

    monkeypatch.setattr(cl, "OUTPUT_DIR", tmp_path)
    settings = cl.SweepSettings(
        speed=60, acc=40, current_limit=800, num_points=3, repeats=1, settle_s=1.0,
        sample_window_s=0.4, position_tolerance=12, move_timeout_s=12.0,
        motor_error_tolerance=60, max_temperature_c=65,
        passes=("loaded",), loaded_prompt=True, output_suffix="loaded",
    )
    obs = [make_obs(direction="loaded", index=i, p_cmd=i / 2, p_read=i / 2, q=i / 2 + 0.05)
           for i in range(3)]
    out_dir, warnings = cl.write_joint_results("index_main", obs, {}, settings, {"servo_id": 1})
    assert out_dir == tmp_path / "index_main_lookup_loaded"
    assert warnings == []
    rows = (out_dir / "index_main_lookup_table.csv").read_text().splitlines()
    assert len(rows) == 4 and all(r.startswith("loaded,") for r in rows[1:])
    meta = (out_dir / "index_main_metadata.yaml").read_text()
    assert "passes:" in meta and "- loaded" in meta and "loaded_prompt: true" in meta
