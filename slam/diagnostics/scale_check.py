#!/usr/bin/env python3
"""A session's SLAM scale against a known length in the scene: the ChArUco board (true scale: 12 x 9 squares of 30 mm).

Two independent measurements, each on one marked section of a session:

  touches  the operator touches the board's four outer corners with one point of the glove (top-left, top-right,
           bottom-right, bottom-left, top-left again), holding still at each. The holds are found from SLAM's own
           speed; the camera positions at the holds are fitted to the corner rectangle (360 x 270 mm). The touching
           point is not the camera: its offset cancels only while the hand keeps one orientation, so the fit also
           estimates the offset (camera frame), and the spread of the hand's orientation over the holds is reported.
  board    the left board camera sees the board while the glove moves. Each frame's camera pose in the board's frame
           comes from the detected corners and the camera's intrinsics (fisheye model, the run's orb.yaml), with no
           SLAM in it; SLAM's camera positions at the same frames are fitted onto those.

Scale is SLAM length / true length (the labels are divided by it; the constant in use is 1.077). SLAM positions are
taken raw, with no scale divided out.

usage: scale_check.py touches RUN_DIR --recording REC --demo N [--rectangle 330x240] [--json OUT]
       scale_check.py board   RUN_DIR --recording REC [--demo N] [--every 3] [--json OUT]
  board without --demo uses the recorder's board slide marks (scale_start / scale_end; every slide is measured and the
  latest accepted one used: the start slide can misread the scale while the IMU initialises); its result carries `accepted`
  (ACCEPT's gates), which learning/build_episode.py requires before it uses the scale for the session's labels.
  RUN_DIR holds refined.tsv and orb.yaml; the left images are RUN_DIR/../../episode/derived/daemon-s02/left/<t>.png.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "slam" / "arm_groundtruth"), str(Path(__file__).resolve().parent)]

import drift_check as dc  # noqa: E402

SQUARES, SQUARE_MM, MARKER_MM = (12, 9), 30.0, 22.0
#: The board's outer corners in the touching order (mm, the board's plane).
CORNERS = np.array([[0, 0, 0], [360, 0, 0], [360, 270, 0], [0, 270, 0], [0, 0, 0]], float)
STILL_MM_S, STILL_MIN_S = 15.0, 1.0


# --------------------------------------------------------------------------- touches

def holds(t_s: np.ndarray, p_mm: np.ndarray, R: np.ndarray, still_mm_s: float = STILL_MM_S, min_s: float = STILL_MIN_S) -> list[dict]:
    """Stretches where the camera moves slower than `still_mm_s` (over 0.3 s) for at least `min_s`: time, median
    position, the rotation in the middle, and the spread of the position."""
    j = np.searchsorted(t_s, t_s + 0.3)
    ok = j < len(t_s)
    speed = np.full(len(t_s), np.inf)
    speed[ok] = np.linalg.norm(p_mm[j[ok]] - p_mm[ok], axis=1) / (t_s[j[ok]] - t_s[ok])
    still = speed < still_mm_s
    out, start = [], None
    for i, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if t_s[i - 1] - t_s[start] >= min_s:
                m = slice(start, i)
                out.append(dict(start_s=float(t_s[start]), end_s=float(t_s[i - 1]), p=np.median(p_mm[m], axis=0),
                                R=R[(start + i) // 2], spread_mm=float(np.linalg.norm(p_mm[m].std(axis=0)))))
            start = None
    return out


def fit_corners(c: np.ndarray, Rc: np.ndarray, corners: np.ndarray, iterations: int = 200) -> dict:
    """Camera positions `c` (N, 3) and rotations `Rc` at the holds against the corner positions: the scale with the
    touching point taken as the camera (`scale_camera`), and with the point's offset in the camera frame estimated
    too (`scale`, `offset_mm`; alternating least squares). With one hand orientation the offset cannot be found and
    does not matter; `orientation_spread_deg` says how far the holds' orientations differ."""
    s0, R0, d0 = dc.similarity(c, corners)
    r0 = c - (s0 * corners @ R0.T + d0)
    o = np.zeros(3)
    for _ in range(iterations):
        tip = c + np.einsum("nij,j->ni", Rc, o)
        s, R, d = dc.similarity(tip, corners)
        o = np.einsum("nji,nj->ni", Rc, s * corners @ R.T + d - c).mean(0)
    tip = c + np.einsum("nij,j->ni", Rc, o)
    s, R, d = dc.similarity(tip, corners)
    r = tip - (s * corners @ R.T + d)
    spread = max(float(np.degrees(np.linalg.norm(dc.matrix_to_rotvec(Rc[i].T @ Rc[k])))) for i in range(len(Rc)) for k in range(len(Rc)))
    pairs = [(i, k) for i in range(len(c)) for k in range(i + 1, len(c)) if np.linalg.norm(corners[i] - corners[k]) > 1]
    ratios = [float(np.linalg.norm(c[i] - c[k]) / np.linalg.norm(corners[i] - corners[k])) for i, k in pairs]
    return dict(scale_camera=float(s0), residual_camera_rms_mm=float(np.sqrt((r0 ** 2).sum(1).mean()) / s0),
                scale=float(s), offset_mm=(o / s).round(1).tolist(), residual_rms_mm=float(np.sqrt((r ** 2).sum(1).mean()) / s),
                orientation_spread_deg=spread, pair_ratios=dict(min=min(ratios), median=float(np.median(ratios)), max=max(ratios), n=len(ratios)))


def rectangle(width_mm: float, height_mm: float, touches_n: int) -> np.ndarray:
    """The touched points in order, going round a width x height rectangle as often as `touches_n` needs."""
    one = np.array([[0, 0, 0], [width_mm, 0, 0], [width_mm, height_mm, 0], [0, height_mm, 0]], float)
    return one[np.arange(touches_n) % 4]


def touches(run: dict, t0: int, t1: int, size_mm: tuple[float, float] | None = None, max_residual_mm: float = 15.0) -> dict:
    """With `size_mm` (width, height of the rectangle the touches span): the longest run of consecutive holds that
    goes round that rectangle within `max_residual_mm` (several laps count), fitted as one. Without it: one lap of
    the board's 360 x 270 outline, five holds or four, as before."""
    if size_mm is not None:
        m = (run["t"] >= t0) & (run["t"] <= t1)
        found = holds((run["t"][m] - t0) / 1e9, run["p"][m] * 1e3, run["R"][m])
        out = dict(holds=len(found), rectangle_mm=list(size_mm), fit=None)
        for n in range(len(found), 3, -1):
            fits = []
            for i in range(len(found) - n + 1):
                seq = found[i:i + n]
                c, Rc = np.array([h["p"] for h in seq]), np.array([h["R"] for h in seq])
                fits.append(dict(fit_corners(c, Rc, rectangle(*size_mm, n)), touches=n, first_hold=i,
                                 lap_repeat_mm=[round(float(np.linalg.norm(c[k + 4] - c[k])), 1) for k in range(n - 4)]))
            best = min(fits, key=lambda f: f["residual_camera_rms_mm"])
            if best["residual_camera_rms_mm"] <= max_residual_mm:
                best["lap_repeat_mm"] = [round(v / best["scale_camera"], 1) for v in best["lap_repeat_mm"]]
                out["fit"] = best
                break
        return out
    m = (run["t"] >= t0) & (run["t"] <= t1)
    t_s, p, R = (run["t"][m] - t0) / 1e9, run["p"][m] * 1e3, run["R"][m]
    found = holds(t_s, p, R)
    out = dict(holds=[dict(start_s=round(h["start_s"], 1), seconds=round(h["end_s"] - h["start_s"], 1), spread_mm=round(h["spread_mm"], 2),
                           p_mm=h["p"].round(0).tolist()) for h in found])
    best = None
    for n in (5, 4):                              # the five touches in order, else four
        for i in range(len(found) - n + 1):
            seq = found[i:i + n]
            c, Rc = np.array([h["p"] for h in seq]), np.array([h["R"] for h in seq])
            fit = fit_corners(c, Rc, CORNERS[:n])
            if best is None or (n == best["touches"] and fit["residual_camera_rms_mm"] < best["residual_camera_rms_mm"]):
                best = dict(fit, touches=n, first_hold=i,
                            return_to_first_corner_mm=float(np.linalg.norm(c[4] - c[0]) / fit["scale_camera"]) if n == 5 else None)
        if best is not None:
            break
    out["fit"] = best
    return out


# --------------------------------------------------------------------------- board in view

def intrinsics(orb_yaml: Path):
    text = Path(orb_yaml).read_text()
    v = {k: float(re.search(rf"Camera1\.{k}:\s*([-\d.eE+]+)", text).group(1)) for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")}
    return np.array([[v["fx"], 0, v["cx"]], [0, v["fy"], v["cy"]], [0, 0, 1]]), np.array([v["k1"], v["k2"], v["k3"], v["k4"]])


def board_poses(images: Path, times: np.ndarray, K: np.ndarray, D: np.ndarray, legacy: bool, min_corners: int = 12):
    """Camera position (mm) and rotation in the board's frame for each time with the board detected."""
    import cv2
    board = cv2.aruco.CharucoBoard(SQUARES, SQUARE_MM, MARKER_MM, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000))
    board.setLegacyPattern(legacy)
    detector = cv2.aruco.CharucoDetector(board)
    obj_all = board.getChessboardCorners()
    t_out, p_out, n_out, err_out = [], [], [], []
    for t in times:
        image = cv2.imread(str(images / f"{int(t)}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        corners, ids, _, _ = detector.detectBoard(image)
        if ids is None or len(ids) < min_corners:
            continue
        obj = obj_all[ids.ravel()].astype(np.float64)
        norm = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        Rb, _ = cv2.Rodrigues(rvec)
        proj = (obj @ Rb.T + tvec.ravel())
        err = np.linalg.norm(proj[:, :2] / proj[:, 2:] - norm, axis=1) * K[0, 0]          # reprojection, about pixels
        if tvec[2, 0] <= 0 or np.median(err) > 3.0:
            continue
        t_out.append(int(t)); p_out.append((-Rb.T @ tvec.ravel())); n_out.append(len(ids)); err_out.append(float(np.median(err)))
    return np.array(t_out, np.int64), np.array(p_out).reshape(-1, 3), np.array(n_out), np.array(err_out)


def board(run: dict, run_dir: Path, t0: int, t1: int, every: int = 3, orb_yaml: Path | None = None) -> dict:
    images = Path(run_dir).resolve().parent.parent / "episode" / "derived" / "daemon-s02" / "left"
    K, D = intrinsics(orb_yaml or Path(run_dir) / "orb.yaml")
    inside = np.nonzero((run["t"] >= t0) & (run["t"] <= t1))[0][::every]
    best = None
    for legacy in (False, True):
        tb, pb, n, err = board_poses(images, run["t"][inside], K, D, legacy)
        if best is None or len(tb) > len(best[0]):
            best = (tb, pb, n, err, legacy)
    tb, pb, n, err, legacy = best
    out = dict(frames_tried=int(len(inside)), frames_with_board=int(len(tb)), legacy_pattern=legacy)
    if len(tb) < 20:
        return dict(out, note="the board was detected in too few frames")
    _, ia, ib = np.intersect1d(run["t"], tb, return_indices=True)
    a, b = run["p"][ia] * 1e3, pb[ib]
    keep = np.ones(len(a), bool)
    for _ in range(3):                                   # refitted without the worst tenth (a bad detection)
        s, R, d = dc.similarity(a[keep], b[keep])
        e = np.linalg.norm(a - (s * b @ R.T + d), axis=1) / s
        keep = e <= np.percentile(e, 90)
    # in the board's plane only: displacements between frames about 1 s apart (depth along the view is the weak part)
    ab = (a - d) @ R / s                                 # SLAM positions in the board's frame, true mm if s is right
    k = np.searchsorted(tb[ib], tb[ib] + 1_000_000_000)
    i = np.nonzero(k < len(ab))[0]
    da, db = np.linalg.norm((ab[k[i]] - ab[i])[:, :2], axis=1), np.linalg.norm((b[k[i]] - b[i])[:, :2], axis=1)
    moving = db > 20
    out.update(scale=float(s), residual_rms_mm=float(np.sqrt((e[keep] ** 2).mean())), residual_max_mm=float(e.max()),
               scale_in_plane=float(s * np.median(da[moving] / db[moving])) if moving.sum() >= 10 else None,
               in_plane_pairs=int(moving.sum()), corners_per_frame_median=int(np.median(n)), reprojection_px_median=float(np.median(err)),
               camera_travel_mm=dict(along_board_x=float(np.ptp(b[:, 0])), along_board_y=float(np.ptp(b[:, 1])), distance=float(np.ptp(b[:, 2]))),
               distance_to_board_mm=dict(min=float(np.abs(b[:, 2]).min()), max=float(np.abs(b[:, 2]).max())))
    return out


#: What a board slide must show before its scale is used for a session's labels.
ACCEPT = dict(frames_with_board=100, reprojection_px=1.0, residual_rms_mm=10.0, in_plane_agreement=0.02, travel_mm=150.0,
              scale=(0.9, 1.25))


def accept(result: dict) -> tuple[bool, list[str]]:
    """Whether a `board` result is good enough to set a session's scale, and why not."""
    why = []
    if "scale" not in result:
        return False, [result.get("note", "no scale")]
    if result["frames_with_board"] < ACCEPT["frames_with_board"]:
        why.append(f"board in {result['frames_with_board']} frames (need {ACCEPT['frames_with_board']})")
    if result["reprojection_px_median"] > ACCEPT["reprojection_px"]:
        why.append(f"reprojection {result['reprojection_px_median']:.2f} px")
    if result["residual_rms_mm"] > ACCEPT["residual_rms_mm"]:
        why.append(f"residual {result['residual_rms_mm']:.1f} mm")
    if result["scale_in_plane"] is None or abs(result["scale_in_plane"] / result["scale"] - 1) > ACCEPT["in_plane_agreement"]:
        why.append(f"in-plane scale {result['scale_in_plane']} against {result['scale']:.4f}")
    travel = max(result["camera_travel_mm"]["along_board_x"], result["camera_travel_mm"]["along_board_y"])
    if travel < ACCEPT["travel_mm"]:
        why.append(f"camera moved only {travel:.0f} mm along the board (need {ACCEPT['travel_mm']:.0f})")
    if not ACCEPT["scale"][0] <= result["scale"] <= ACCEPT["scale"][1]:
        why.append(f"scale {result['scale']:.3f} outside {ACCEPT['scale']}")
    return not why, why


def main(argv=None) -> int:
    from learning.slam_replay_episode import demo_window, scale_windows
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("touches", "board")); p.add_argument("run_dir", type=Path)
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--demo", type=int, help="the marked demo to use; without it, the session's board slide marks "
                   "(the recorder's scale step)")
    p.add_argument("--window-from", type=Path, help="the run whose first pose the demo's seconds count from (default RUN_DIR)")
    p.add_argument("--every", type=int, default=3); p.add_argument("--json", type=Path)
    p.add_argument("--rectangle", metavar="WxH", help="touches: the rectangle the touched points span, mm (e.g. 330x240: the same "
                   "spot of each corner square of the 12 x 9 board); every lap is used. Default: one lap of the 360x270 outline")
    p.add_argument("--intrinsics", type=Path, help="orb.yaml with the camera intrinsics (default RUN_DIR/orb.yaml); the same physical camera serves every backend, so point a run without its own yaml at the stereo-IMU run's")
    a = p.parse_args(argv)
    run = dc.read_run(a.run_dir)
    ref_dir = a.window_from or a.run_dir
    ref = run if a.window_from is None else dc.read_run(ref_dir)
    if a.demo is not None:
        s0, s1, _ = demo_window(ref_dir, a.recording, a.demo)
    else:
        windows = scale_windows(ref_dir, a.recording)
        if not windows:
            print(json.dumps(dict(what=a.what, run=a.run_dir.name, accepted=False, reasons=["the session has no board slide marks"])))
            return 3
        if a.what == "board" and len(windows) > 1:
            # 2026-11-24 (tagtest_01): the slide at the session's start misread the stereo-IMU scale (0.991, residual
            # 11.6 mm) while the IMU was initialising; the one at the end read 1.0385 (0.8 mm), matching the replays.
            # Every slide is measured; the latest accepted one is used, else the latest.
            results = []
            for w0, w1, info in windows:
                q0, q1 = int(ref["t"][0] + w0 * 1e9), int(ref["t"][0] + w1 * 1e9)
                r = dict(window_s=[round(w0, 2), round(w1, 2)], phase=info.get("phase"), slide=info["slide"],
                         **board(run, a.run_dir, q0, q1, a.every, a.intrinsics))
                r["accepted"], r["reasons"] = accept(r)
                results.append(r)
            chosen = next((r for r in reversed(results) if r["accepted"]), results[-1])
            result = dict(what=a.what, run=a.run_dir.name, demo=None, **chosen,
                          slides=[{k: r.get(k) for k in ("slide", "phase", "window_s", "scale", "scale_in_plane",
                                                        "residual_rms_mm", "frames_with_board", "accepted", "reasons")}
                                  for r in results])
            text = json.dumps(result, indent=1, default=float)
            if a.json:
                a.json.write_text(text + "\n")
            print(text)
            return 0
        s0, s1, _ = windows[-1]
    t0, t1 = int(ref["t"][0] + s0 * 1e9), int(ref["t"][0] + s1 * 1e9)
    size = tuple(float(v) for v in a.rectangle.lower().split("x")) if a.rectangle else None
    result = touches(run, t0, t1, size) if a.what == "touches" else board(run, a.run_dir, t0, t1, a.every, a.intrinsics)
    result = dict(what=a.what, run=a.run_dir.name, demo=a.demo, window_s=[round(s0, 2), round(s1, 2)], **result)
    if a.what == "board":
        result["accepted"], result["reasons"] = accept(result)
    text = json.dumps(result, indent=1, default=float)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
