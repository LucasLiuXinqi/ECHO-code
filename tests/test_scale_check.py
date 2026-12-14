"""Scale check (slam/diagnostics/scale_check.py) on drawn data: corner touches with a known scale and tip offset.
Code checks only; the board detection needs real images and is not tested here."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slam" / "diagnostics"))

import drift_check as dc  # noqa: E402
import scale_check as sc  # noqa: E402


def drawn(scale, offset_mm, turn_deg):
    """A hand touching the five corners, 2 s still at each, 1.5 s moving between; SLAM positions `scale` too long.
    The camera sits `offset_mm` (camera frame) from the touching point, and the hand turns `turn_deg` more per corner."""
    Rb = dc.rotvec_to_matrix(np.array([0.4, -0.2, 0.9]))[0]
    t, p, R = [], [], []
    now = 0.0
    for k, corner in enumerate(sc.CORNERS):
        Rc = dc.rotvec_to_matrix(np.radians(turn_deg * k) * np.array([0.0, 1.0, 0.0]))[0]
        cam = Rb @ corner + np.array([100.0, 50.0, 700.0]) - Rc @ np.asarray(offset_mm, float)
        if p:
            for f in np.linspace(0, 1, 46)[1:-1]:
                t.append(now); p.append(p_prev + (cam - p_prev) * f); R.append(Rc); now += 1 / 30
        for _ in range(60):
            t.append(now); p.append(cam); R.append(Rc); now += 1 / 30
        p_prev = cam
    return np.array(t), np.array(p) * scale, np.array(R)


def run_of(t, p, R):
    return dict(t=(1_000_000_000 + t * 1e9).astype(np.int64), p=p / 1e3, R=R)


def test_touches_recover_the_scale_when_the_hand_keeps_its_orientation():
    t, p, R = drawn(1.08, (30, -120, 90), 0.0)
    out = sc.touches(run_of(t, p, R), 1_000_000_000, int(1_000_000_000 + t[-1] * 1e9))
    assert len(out["holds"]) == 5 and out["fit"]["touches"] == 5
    assert abs(out["fit"]["scale_camera"] - 1.08) < 1e-3 and out["fit"]["return_to_first_corner_mm"] < 0.01
    assert out["fit"]["orientation_spread_deg"] < 0.01


def test_a_turning_hand_biases_the_camera_fit_and_the_offset_fit_corrects_it():
    t, p, R = drawn(1.08, (30, -120, 90), 6.0)
    fit = sc.touches(run_of(t, p, R), 1_000_000_000, int(1_000_000_000 + t[-1] * 1e9))["fit"]
    assert fit["orientation_spread_deg"] > 20 and abs(fit["scale_camera"] - 1.08) > 0.005      # the offset does not cancel
    # the offset along the turning axis (y here) cannot be found from turns about that axis, and does not matter
    assert abs(fit["scale"] - 1.08) < 2e-3 and np.allclose(np.array(fit["offset_mm"])[[0, 2]], (30, 90), atol=2.0)
    assert fit["residual_rms_mm"] < fit["residual_camera_rms_mm"]


def test_two_laps_of_a_given_rectangle_are_fitted_together():
    """Eight touches going twice round a 330 x 240 rectangle (the same spot of each corner square)."""
    corners = sc.rectangle(330, 240, 8)
    saved, sc.CORNERS = sc.CORNERS, corners
    try:
        t, p, R = drawn(1.01, (20, -60, 40), 0.0)
    finally:
        sc.CORNERS = saved
    out = sc.touches(run_of(t, p, R), 1_000_000_000, int(1_000_000_000 + t[-1] * 1e9), (330, 240))
    assert out["holds"] == 8 and out["fit"]["touches"] == 8 and abs(out["fit"]["scale_camera"] - 1.01) < 1e-3
    assert out["fit"]["lap_repeat_mm"] == [0.0, 0.0, 0.0, 0.0]


def test_a_board_slide_is_accepted_only_when_it_is_good_enough():
    good = dict(frames_with_board=349, scale=1.012, scale_in_plane=1.016, residual_rms_mm=4.6, reprojection_px_median=0.32,
                camera_travel_mm=dict(along_board_x=476.0, along_board_y=427.0, distance=327.0))
    assert sc.accept(good) == (True, [])
    assert sc.accept(dict(good, frames_with_board=40))[0] is False
    assert sc.accept(dict(good, scale_in_plane=1.06))[0] is False                # depth and in-plane disagree
    assert sc.accept(dict(good, camera_travel_mm=dict(along_board_x=60.0, along_board_y=40.0, distance=300.0)))[0] is False
    assert sc.accept(dict(frames_with_board=3, note="the board was detected in too few frames")) == (False, ["the board was detected in too few frames"])
