"""Drift checks inside one SLAM session, from what a session already records.

  B  gyro:    SLAM's rotation over each short window against the gyro's, integrated over the same window. Works while
              the glove moves; nothing has to be held still.
     quiet:   where the IMU reads little motion (the glove need not be perfectly still), SLAM's speed and turn rate.
              The hand's own sway is in that figure, so it bounds the drift rate from above.
  C  gravity: in the quiet windows the accelerometer reads gravity; turned into the map by SLAM's orientation it must
              keep pointing the same way. Roll and pitch drift tilt it; yaw drift does not show.
  D  backends: two runs' positions after one alignment over the session, against time, and for a time span how much
              their displacement over that span differs (slow drift the 1 s rule lets through).

B and C use the raw IMU, which the images do not influence. A stereo-IMU run fuses that same IMU, so on it they
partly agree by construction; on a stereo-only run they are independent. Everything is reported, nothing dropped.

usage: drift_check.py RUN_DIR [--check RUN_DIR] [-o OUT.json]
  RUN_DIR holds refined.tsv, imu.tsv and orb.yaml (IMU.T_b_c1), as scripts/process_demo.sh writes them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arm_groundtruth"))

#: Window of the gyro comparison (s).
GYRO_WINDOW_S = 0.5
#: A quiet window: this long, the gyro (bias removed) under QUIET_GYRO_DEG_S throughout and the accelerometer's
#: magnitude within QUIET_ACC_STD of its mean. Loose on purpose: a worn glove is never perfectly still.
QUIET_WINDOW_S = 0.5
QUIET_GYRO_DEG_S = 5.0
QUIET_ACC_STD = 0.15
MAX_POSE_GAP_S = 0.1


# --------------------------------------------------------------------------- inputs

def read_imu(path: Path) -> dict:
    """imu.tsv: t (ns), gyro (rad/s) and accelerometer (m/s^2), in the IMU's frame."""
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    order = np.argsort(a[:, 0], kind="stable")
    return dict(t=a[order, 0].astype(np.int64), gyro=a[order, 1:4], acc=a[order, 4:7])


def read_R_cam_imu(orb_yaml: Path) -> np.ndarray:
    """Rotation taking IMU-frame vectors into the left camera's frame, from the run's IMU.T_b_c1 (camera to body)."""
    m = re.search(r"IMU\.T_b_c1:.*?data:\s*\[([^\]]+)\]", Path(orb_yaml).read_text(), re.S)
    if not m:
        raise ValueError(f"{orb_yaml}: no IMU.T_b_c1")
    return np.array([float(x) for x in m.group(1).split(",")]).reshape(4, 4)[:3, :3].T


def read_run(run_dir: Path) -> dict:
    from label_error import read_slam
    t, p, R, _ = read_slam(Path(run_dir) / "refined.tsv", None)
    return dict(t=t, p=p, R=R)


# --------------------------------------------------------------------------- rotations (numpy only)

def rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    v = np.atleast_2d(v)
    angle = np.linalg.norm(v, axis=1)
    k = v / np.where(angle > 0, angle, 1.0)[:, None]
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R).reshape(-1, 3, 3)
    angle = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    axis = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    n = np.linalg.norm(axis, axis=1)
    return axis / np.where(n > 1e-12, n, 1.0)[:, None] * angle[:, None]   # windows here turn far less than 180 deg


def window_rotations(t: np.ndarray, gyro: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The gyro's rotation over each [start, end): IMU frame at the start from IMU frame at the end, (N, 3, 3).
    Samples are taken whole (no split at the window edges: at 235 Hz that is under 4 ms of turning)."""
    dt = np.diff(t.astype(float)) * 1e-9
    dt = np.append(dt, np.median(dt))
    steps = rotvec_to_matrix(gyro * np.minimum(dt, 0.05)[:, None])        # a gap is not integrated as motion
    i0, i1 = np.searchsorted(t, starts), np.searchsorted(t, ends)
    out = np.tile(np.eye(3), (len(starts), 1, 1))
    live = np.ones(len(starts), bool)
    for k in range(int((i1 - i0).max()) if len(starts) else 0):
        live &= i0 + k < i1
        if not live.any():
            break
        out[live] = out[live] @ steps[i0[live] + k]
    return out


# --------------------------------------------------------------------------- B: gyro

def gyro_check(run: dict, imu: dict, R_cam_imu: np.ndarray, window_s: float = GYRO_WINDOW_S) -> dict:
    """Per window: SLAM's rotation against the gyro's, as a rate (deg/s). The gyro's constant bias is fitted from the
    session (median residual) and removed; it is reported."""
    t, R = run["t"], run["R"]
    j = np.searchsorted(t, t + int(window_s * 1e9))
    i = np.arange(len(t))
    pick, last = [], -1
    for a in i[j < len(t)]:                                                # windows one after another, no overlap
        if a >= last and (t[j[a]] - t[a]) * 1e-9 <= window_s + MAX_POSE_GAP_S:
            pick.append(a); last = j[a]
    i = np.array(pick, int); j = j[i] if len(i) else i
    inside = (t[i] >= imu["t"][0]) & (t[j] <= imu["t"][-1]) if len(i) else np.zeros(0, bool)
    i, j = i[inside], j[inside]
    if len(i) < 5:
        return dict(windows=int(len(i)), note="too few windows with poses and IMU")
    dt = (t[j] - t[i]) * 1e-9
    slam = np.einsum("nji,njk->nik", R[i], R[j])                           # camera at i from camera at j
    slam_imu = np.einsum("ji,njk,kl->nil", R_cam_imu, slam, R_cam_imu)     # the same, in the IMU's frame

    def residual(bias):
        g = window_rotations(imu["t"], imu["gyro"] - bias, t[i], t[j])
        return matrix_to_rotvec(np.einsum("nji,njk->nik", g, slam_imu)) / dt[:, None]

    bias = np.zeros(3)
    for _ in range(2):
        bias = bias - np.median(residual(bias), axis=0)                    # residual = SLAM rate minus gyro rate
    deg_s = np.degrees(np.linalg.norm(residual(bias), axis=1))
    return dict(windows=int(len(i)), window_s=window_s, t=t[i], deg_s=deg_s,
                gyro_bias_deg_s=[float(x) for x in np.degrees(bias)],
                p50_deg_s=float(np.median(deg_s)), p95_deg_s=float(np.percentile(deg_s, 95)), max_deg_s=float(deg_s.max()))


# --------------------------------------------------------------------------- B, C: quiet windows

def quiet_windows(imu: dict, gyro_bias_deg_s=(0, 0, 0), window_s: float = QUIET_WINDOW_S,
                  gyro_deg_s: float = QUIET_GYRO_DEG_S, acc_std: float = QUIET_ACC_STD) -> dict:
    """Windows where the IMU reads little motion: start and end (ns) and the mean accelerometer reading."""
    t = imu["t"]
    edges = np.arange(t[0], t[-1], int(window_s * 1e9))
    idx = np.searchsorted(t, edges)
    rate = np.degrees(np.linalg.norm(imu["gyro"] - np.radians(gyro_bias_deg_s), axis=1))
    mag = np.linalg.norm(imu["acc"], axis=1)
    start, end, acc = [], [], []
    for a, b, t0, t1 in zip(idx[:-1], idx[1:], edges[:-1], edges[1:]):
        if b - a < 10 or np.diff(t[a:b]).max() > 50_000_000:
            continue
        if rate[a:b].max() < gyro_deg_s and mag[a:b].std() < acc_std:
            start.append(t0); end.append(t1); acc.append(imu["acc"][a:b].mean(0))
    return dict(start=np.array(start, np.int64), end=np.array(end, np.int64), acc=np.array(acc).reshape(-1, 3),
                windows_examined=int(len(edges) - 1))


def pose_at(run: dict, when: np.ndarray):
    """Position (linear) and the nearest pose's rotation at `when`; `ok` where poses lie within MAX_POSE_GAP_S on both
    sides."""
    t = run["t"]
    hi = np.clip(np.searchsorted(t, when), 1, len(t) - 1)
    lo = hi - 1
    ok = (when >= t[0]) & (when <= t[-1]) & ((t[hi] - t[lo]) * 1e-9 <= MAX_POSE_GAP_S)
    w = np.clip((when - t[lo]) / np.maximum(t[hi] - t[lo], 1), 0, 1)[:, None]
    p = run["p"][lo] * (1 - w) + run["p"][hi] * w
    return p, run["R"][np.where(w[:, 0] < 0.5, lo, hi)], ok


def quiet_check(run: dict, quiet: dict, R_cam_imu: np.ndarray, scale: float = 1.0) -> dict:
    """In the quiet windows: SLAM's speed (mm/s, positions divided by `scale`) and turn rate (deg/s), and the tilt of
    the accelerometer's reading in the map against its direction over the session (deg)."""
    if not len(quiet["start"]):
        return dict(windows=0, note="no quiet window")
    p0, R0, ok0 = pose_at(run, quiet["start"]); p1, R1, ok1 = pose_at(run, quiet["end"])
    _, Rm, okm = pose_at(run, (quiet["start"] + quiet["end"]) // 2)     # the window's mean reading, the middle's pose
    ok = ok0 & ok1 & okm
    if ok.sum() < 3:
        return dict(windows=int(ok.sum()), note="too few quiet windows with poses")
    dt = (quiet["end"] - quiet["start"])[ok] * 1e-9
    speed = np.linalg.norm(p1[ok] - p0[ok], axis=1) / scale * 1e3 / dt
    turn = np.degrees(np.linalg.norm(matrix_to_rotvec(np.einsum("nji,njk->nik", R0[ok], R1[ok])), axis=1)) / dt
    up = np.einsum("nij,jk,nk->ni", Rm[ok], R_cam_imu, quiet["acc"][ok])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    mean = up.mean(0) / np.linalg.norm(up.mean(0))
    tilt = np.degrees(np.arccos(np.clip(up @ mean, -1, 1)))
    third = max(1, len(up) // 3)
    a, b = up[:third].mean(0), up[-third:].mean(0)
    drift = float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    t = quiet["start"][ok]
    return dict(windows=int(ok.sum()), t=t, speed_mm_s=speed, turn_deg_s=turn, tilt_deg=tilt,
                speed_p50_mm_s=float(np.median(speed)), speed_p95_mm_s=float(np.percentile(speed, 95)),
                turn_p50_deg_s=float(np.median(turn)),
                tilt_p50_deg=float(np.median(tilt)), tilt_p95_deg=float(np.percentile(tilt, 95)), tilt_max_deg=float(tilt.max()),
                tilt_first_to_last_third_deg=drift, span_s=float((t[-1] - t[0]) * 1e-9),
                acc_magnitude_m_s2=float(np.linalg.norm(quiet["acc"][ok], axis=1).mean()))


# --------------------------------------------------------------------------- D: two backends

def similarity(a: np.ndarray, b: np.ndarray):
    """Scale s, rotation R and shift d with a ~ s R b + d (Umeyama)."""
    ma, mb = a.mean(0), b.mean(0)
    H = (a - ma).T @ (b - mb) / len(a)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / ((b - mb) ** 2).sum(1).mean())
    return s, R, ma - s * R @ mb


def backend_check(run: dict, check: dict, scale: float = 1.0) -> dict:
    """The check run laid onto the label run with one similarity over the session; their separation at common times
    (mm, label positions divided by `scale`), which shows one run drifting away from the other over the session. The
    runs' own poses are kept for span_displacement_mm, which needs no alignment."""
    t, ia, ib = np.intersect1d(run["t"], check["t"], return_indices=True)
    if len(t) < 30:
        return dict(common=int(len(t)), note="too few common poses")
    keep = np.ones(len(t), bool)
    for _ in range(3):                      # refitted without the worst tenth: one failure must not tilt the alignment
        s, R, d = similarity(run["p"][ia][keep], check["p"][ib][keep])
        difference = (run["p"][ia] - (s * check["p"][ib] @ R.T + d)) / scale * 1e3
        mm = np.linalg.norm(difference, axis=1)
        keep = mm <= np.percentile(mm, 90)
    minutes = ((t - t[0]) * 1e-9 // 60).astype(int)
    # Scale between the runs from their 1 s displacements (median ratio: a failure in one run does not move it).
    k = np.searchsorted(t, t + 1_000_000_000)
    i = np.nonzero(k < len(t))[0]
    da, db = (np.linalg.norm(x[k[i]] - x[i], axis=1) for x in (run["p"][ia], check["p"][ib]))
    moving = db > 0.01
    ratio = float(np.median(da[moving] / db[moving])) if moving.sum() >= 10 else s
    return dict(common=int(len(t)), t=t, scale_onto_label=s, scale_from_1s_motion=ratio, label_scale_divided=scale,
                pa=run["p"][ia], Ra=run["R"][ia], pb=check["p"][ib] * ratio, Rb=check["R"][ib],
                p50_mm=float(np.median(mm)), p95_mm=float(np.percentile(mm, 95)), max_mm=float(mm.max()),
                median_mm_by_minute=[float(np.median(mm[minutes == m])) for m in range(minutes.max() + 1) if (minutes == m).any()])


def span_displacement_mm(backends: dict, start_ns: int, end_ns: int):
    """How much the two runs' displacement from `start_ns` to `end_ns` differs (mm); None without poses near both.
    Each run's displacement is taken in its own camera frame at the start, so no alignment of the maps enters: this
    is label_error's 1 s rule stretched over the span, where slow drift adds up."""
    if "t" not in backends:
        return None
    t = backends["t"]
    i, j = np.searchsorted(t, start_ns), np.searchsorted(t, end_ns) - 1
    if i >= len(t) or j <= i or t[i] - start_ns > 500_000_000 or end_ns - t[j] > 500_000_000:
        return None
    a = backends["Ra"][i].T @ (backends["pa"][j] - backends["pa"][i])
    b = backends["Rb"][i].T @ (backends["pb"][j] - backends["pb"][i])
    return float(np.linalg.norm(a - b) / backends["label_scale_divided"] * 1e3)


# --------------------------------------------------------------------------- session

def span_summary(session: dict, start_ns: int, end_ns: int) -> dict:
    """A time span's share of each check (a demo): gyro residual, quiet windows, and the two runs' displacement."""
    out = {}
    for name, r in session["runs"].items():
        g = r["gyro"]
        if "t" in g:
            m = (g["t"] >= start_ns) & (g["t"] < end_ns)
            if m.any():
                out[f"{name}_gyro_p95_deg_s"] = float(np.percentile(g["deg_s"][m], 95))
                out[f"{name}_gyro_max_deg_s"] = float(g["deg_s"][m].max())
        q = r["quiet"]
        if "t" in q:
            m = (q["t"] >= start_ns) & (q["t"] < end_ns)
            if m.any():
                out[f"{name}_quiet_windows"] = int(m.sum())
                out[f"{name}_quiet_speed_max_mm_s"] = float(q["speed_mm_s"][m].max())
                out[f"{name}_tilt_max_deg"] = float(q["tilt_deg"][m].max())
    if session.get("backends"):
        out["backends_displacement_differs_mm"] = span_displacement_mm(session["backends"], start_ns, end_ns)
    return out


def check_session(label_dir: Path, check_dir: Path | None = None, scale: float = 1.0) -> dict:
    """All checks for a session, in the board's clock (the runs' timestamps). Arrays are kept for span_summary;
    `report` drops them."""
    label_dir = Path(label_dir)
    imu = read_imu(label_dir / "imu.tsv")
    R_cam_imu = read_R_cam_imu(label_dir / "orb.yaml")
    runs = {label_dir.name: read_run(label_dir)}
    if check_dir is not None and (Path(check_dir) / "refined.tsv").is_file():
        runs[Path(check_dir).name] = read_run(check_dir)
    session = dict(runs={}, backends=None, quiet_rule=dict(window_s=QUIET_WINDOW_S, gyro_under_deg_s=QUIET_GYRO_DEG_S,
                                                           acc_magnitude_std_under_m_s2=QUIET_ACC_STD), scale_divided=scale)
    for k, (name, run) in enumerate(runs.items()):
        gyro = gyro_check(run, imu, R_cam_imu)
        quiet = quiet_windows(imu, gyro.get("gyro_bias_deg_s", (0, 0, 0)))
        # The check run's map has the label run's scale only after the alignment below; its speeds are left unscaled.
        session["runs"][name] = dict(poses=int(len(run["t"])), gyro=gyro, quiet_windows_in_imu=int(len(quiet["start"])),
                                     quiet=quiet_check(run, quiet, R_cam_imu, scale if k == 0 else 1.0))
    if len(runs) == 2:
        a, b = runs.values()
        session["backends"] = backend_check(a, b, scale)
    return session


def report(session: dict) -> dict:
    """The session's figures without the per-window arrays (JSON)."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
        return x
    return strip(session)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--check", type=Path, help="a second run of the same session (e.g. orbinit_stereo)")
    p.add_argument("--scale", type=float, default=1.0, help="SLAM scale the label positions are divided by")
    p.add_argument("-o", "--out", type=Path)
    a = p.parse_args(argv)
    text = json.dumps(report(check_session(a.run_dir, a.check, a.scale)), indent=2, default=float)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
