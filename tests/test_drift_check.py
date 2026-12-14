"""Drift checks on drawn trajectories with a known fault added. These check the code, not the
hardware: the IMU here is computed from the drawn motion, with no noise or bias beyond what a test adds."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slam" / "diagnostics"))

import drift_check as dc  # noqa: E402

R_CAM_IMU = dc.rotvec_to_matrix(np.array([0.3, -1.1, 0.4]))[0]
G = np.array([0.0, 0.0, 9.81])


def drawn(seconds=60.0, bias=(0.0, 0.0, 0.0)):
    """A glove that turns and moves for 4 s, then rests 2 s, repeated. Poses at 30 Hz (camera in the map), IMU at
    200 Hz from the same motion; the accelerometer reads gravity only (the drawn accelerations are left out)."""
    def motion(t):
        active = np.minimum(t % 6.0, 4.0) / 4.0                             # 0..1 over the moving part, held in the rest
        phase = (t // 6.0) + (1 - np.cos(np.pi * active)) / 2               # smooth, stops in every rest
        rv = np.stack([0.5 * np.sin(1.3 * phase), 0.4 * np.sin(0.9 * phase + 1), 0.6 * np.sin(0.7 * phase + 2)], 1)
        p = np.stack([0.2 * np.sin(phase), 0.15 * np.cos(0.8 * phase), 0.1 * np.sin(1.7 * phase)], 1)
        return dc.rotvec_to_matrix(rv), p
    ti = np.arange(0, seconds, 1 / 200)
    R_map_cam, _ = motion(ti)
    R_map_imu = R_map_cam @ R_CAM_IMU
    step = np.einsum("nji,njk->nik", R_map_imu[:-1], R_map_imu[1:])
    gyro = np.vstack([dc.matrix_to_rotvec(step) * 200, np.zeros((1, 3))]) + np.asarray(bias)
    acc = np.einsum("nji,j->ni", R_map_imu, G)
    imu = dict(t=(1e12 + ti * 1e9).astype(np.int64), gyro=gyro, acc=acc)
    ts = np.arange(0.5, seconds - 0.5, 1 / 30)
    R, p = motion(ts)
    return dict(t=(1e12 + ts * 1e9).astype(np.int64), p=p, R=R), imu, ts


def test_a_clean_run_agrees_with_its_imu_and_the_bias_is_recovered():
    run, imu, _ = drawn(bias=(0.01, -0.02, 0.005))
    g = dc.gyro_check(run, imu, R_CAM_IMU)
    assert g["windows"] > 100 and g["p95_deg_s"] < 0.2
    assert np.allclose(np.radians(g["gyro_bias_deg_s"]), (0.01, -0.02, 0.005), atol=2e-3)
    quiet = dc.quiet_windows(imu, g["gyro_bias_deg_s"])
    q = dc.quiet_check(run, quiet, R_CAM_IMU)
    # The drawn accelerometer carries no linear acceleration, so the slow ends of each move also count as quiet:
    # the median is the rests.
    assert q["windows"] >= 10 and q["speed_p50_mm_s"] < 1 and q["tilt_p95_deg"] < 0.1


def test_orientation_drift_shows_in_the_gyro_residual_and_the_tilt():
    run, imu, ts = drawn()
    drift = dc.rotvec_to_matrix(np.outer(np.clip(ts - 30, 0, None), [np.radians(0.5), 0, 0]))   # 0.5 deg/s after 30 s
    run["R"] = drift @ run["R"]
    g = dc.gyro_check(run, imu, R_CAM_IMU)
    late = g["deg_s"][g["t"] > 1e12 + 32e9]
    assert 0.3 < np.median(late) < 0.7 and np.median(g["deg_s"][g["t"] < 1e12 + 29e9]) < 0.1
    q = dc.quiet_check(run, dc.quiet_windows(imu), R_CAM_IMU)
    assert q["tilt_max_deg"] > 5 and q["tilt_first_to_last_third_deg"] > 3


def test_position_drift_shows_in_the_quiet_speed_and_between_backends(tmp_path):
    run, imu, ts = drawn()
    drifting = dict(run, p=run["p"] + np.outer(np.clip(ts - 30, 0, None), [0.005, 0, 0]))     # 5 mm/s after 30 s
    q = dc.quiet_check(drifting, dc.quiet_windows(imu), R_CAM_IMU)
    assert 4.9 < np.median(q["speed_mm_s"][q["t"] > 1e12 + 31e9]) < 5.1 and np.median(q["speed_mm_s"][q["t"] < 1e12 + 29e9]) < 1
    b = dc.backend_check(drifting, dict(run, p=run["p"] * 0.9))                                 # the other run: own scale
    span = dc.span_displacement_mm(b, int(1e12 + 40e9), int(1e12 + 50e9))
    assert 35 < span < 65                              # 50 mm over the 10 s span, less what the alignment absorbs
    assert dc.span_displacement_mm(b, int(1e12 + 5e9), int(1e12 + 15e9)) < 15
    session = dict(runs=dict(label=dict(gyro=dc.gyro_check(drifting, imu, R_CAM_IMU), quiet=q)), backends=b)
    s = dc.span_summary(session, int(1e12 + 40e9), int(1e12 + 50e9))
    assert s["label_quiet_windows"] >= 1 and s["label_quiet_speed_max_mm_s"] > 4 and s["backends_displacement_differs_mm"] == span
    assert "t" not in dc.report(session)["runs"]["label"]["gyro"]
