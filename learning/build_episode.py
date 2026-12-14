#!/usr/bin/env python3
"""Glove demonstration session -> one aligned episode per kept demo.

    python -m learning.build_episode RECORDING PROCESSED OUT [--views view0] [--task TEXT]

RECORDING  the glove_demo recording, $ECHO_DATA/recordings/glove_demo/NAME; its NAME.launch folder holds
           demos.jsonl (the operator's marks) and session.json.
PROCESSED  $ECHO_DATA/processed/glove_demo/NAME, from scripts/process_demo.sh:
             runs/orbinit_stereo_imu/refined.tsv   label trajectory (ORB-SLAM3 stereo-IMU, refined)
             runs/orbinit_stereo/refined.tsv       the drop rule's second backend
             episode/derived/daemon-s02/frames.parquet   board camera stamps and receipts (clock check)
             glove/                                glove_view.py extract: frames.csv, frames/view*/, encoders.csv, extract.json
OUT        one folder per kept demo, NAME_demoNNN (learning/episode.py's format), and NAME_build.json with every demo's
           outcome and the reasons for each drop.

Clocks: everything ends on the recording host's CLOCK_MONOTONIC. Fisheye frames are on it already (V4L2 stamps). The
encoder daemon and the board cameras both stamp the board's CLOCK_MONOTONIC, so SLAM's pair times map to
the host through the encoder fit `extract` made; the board cameras' own receipts check that (every frame must arrive
after its mapped stamp).

Labels: the arm pose is the view0 fisheye's frame, T_map_fisheye = S(T_map_camleft) @ T_camleft_fisheye, where S divides
SLAM's positions by the constant scale (1.077) and T_camleft_fisheye comes from
calibration/config/hand_frames.yaml. Hand state and hand target are both the glove's travel (the commanded value).
Images: the glove fisheye views, cropped per calibration/config/hand_frames.yaml.

A demo is dropped when it is not marked keep; when any of its frames lacks a pose (main map), the joints or an image; or
when its 1 s motion disagrees with ORB stereo's by more than 30 mm (label_error.py's rule, the stereo trajectory scaled
onto stereo-IMU over the session, the scale refitted without windows over 30 mm), or ORB stereo covers too little of it
to check. Wrist turns over 48 deg/s and speeds
over 150 mm/s are reported, not dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_collection"))
sys.path.insert(0, str(ROOT / "slam" / "arm_groundtruth"))
sys.path.insert(0, str(ROOT / "slam" / "diagnostics"))

from learning import frames as hand_frames  # noqa: E402
from learning.episode import VIEWS, PoseTrack, Track, build_episode  # noqa: E402
from learning.poses import rotation_angle_deg  # noqa: E402

LABEL_RUN = "orbinit_stereo_imu"
CHECK_RUN = "orbinit_stereo"
#: Constant SLAM scale (SLAM motion / true motion), median of 27 translating arm recordings.
SLAM_SCALE = 1.077
DROP_MM = 30.0
#: The second backend must cover at least this share of a demo's 1 s windows for the drop rule to vouch for it.
MIN_CHECK_SHARE = 0.5
MAX_POSE_GAP_NS = 100_000_000
WRIST_TURN_DEG_S = 48.0
ARM_SPEED_MM_S = 150.0
MIN_FRAMES = 10
#: Encoder gaps a frame's joints may be interpolated across. Sessions recorded with the board's encoder daemon under
#: SCHED_FIFO have no gap over 22 ms in a
#: 20 min test, so a gap over 50 ms there is a fault and the frame gets no joints. Earlier sessions keep 120 ms.
ENCODER_GAP_RT_NS = 50_000_000


# --------------------------------------------------------------------------- inputs

def load_demos(path: Path) -> list[dict]:
    """[{demo, start_ns, end_ns, label}] from the launcher's demos.jsonl; a demo without an end is left out, and so are
    marks that belong to no demo (the scale step's)."""
    demos: dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "demo" not in r:                      # the board slide's scale_start / scale_end / scale_skipped marks
            continue
        d = demos.setdefault(int(r["demo"]), dict(demo=int(r["demo"]), start_ns=None, end_ns=None, label=None))
        if r["event"] == "demo_start":
            d["start_ns"] = int(r["t_host_ns"])
        elif r["event"] == "demo_end":
            d["end_ns"] = int(r["t_host_ns"])
        elif r["event"] == "demo_label":
            d["label"] = r["label"]
    return [d for _, d in sorted(demos.items()) if d["start_ns"] is not None and d["end_ns"] is not None]


def encoder_clock(extract: dict) -> dict:
    for c in extract["clock_mappings"]:
        if str(c.get("source", "")).startswith("glove encoders"):
            return c
    raise ValueError("extract.json has no glove encoder clock mapping")


def slam_track(tsv: Path, clock: dict) -> dict:
    """Valid main-map poses of a refined.tsv: host times, T_map_camleft (N, 4, 4), and the board times."""
    from glove_view import board_to_host
    from label_error import read_slam
    t_board, p, R, _ = read_slam(tsv, None)
    if len(t_board) < 2:
        raise ValueError(f"{tsv}: fewer than two valid poses")
    T = np.tile(np.eye(4), (len(t_board), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p
    return dict(t_host=board_to_host(t_board, clock), t_board=t_board, T=T)


def camera_clock_check(frames_parquet: Path, clock: dict) -> dict:
    """The board cameras' receipts against their stamps mapped through the encoder fit: on a shared board clock every
    frame arrives after its mapped stamp, a transport-and-encode delay later. Refuses a mapping that breaks that."""
    import pyarrow.parquet as pq
    from glove_view import board_to_host, percentiles
    table = pq.read_table(frames_parquet, columns=["timestamp_ns", "host_receive_ns"]).to_pydict()
    ts = np.array([t for t, h in zip(table["timestamp_ns"], table["host_receive_ns"]) if h is not None], np.int64)
    rx = np.array([h for h in table["host_receive_ns"] if h is not None], np.int64)
    if not len(ts):
        raise ValueError(f"{frames_parquet}: no board camera receipts")
    delay_ms = (rx - board_to_host(ts, clock)) / 1e6
    early = float((delay_ms < -1.0).mean())
    result = dict(frames=int(len(ts)), receipt_minus_mapped_stamp_ms=percentiles(delay_ms), arrived_before_stamp_share=early)
    if early > 0.001 or np.median(delay_ms) > 500:
        raise ValueError(f"board camera stamps do not map onto the host through the encoder fit ({result}): the shared "
                         "board clock assumption fails for this session")
    return result


def cross_disagreement(label_tsv: Path, check_tsv: Path, clock: dict, drop_mm: float = DROP_MM) -> dict:
    """1 s motion of the two runs at common pair times, as label_error.disagreement: host start times, mm, scale.

    One difference: the second run's scale is refitted twice without the windows over `drop_mm`. A session runs many
    minutes, and one SLAM failure in it would otherwise pull the scale and inflate every demo's disagreement (a 60 mm
    jump in a drawn 40 s session moved it from 1.075 to 0.995)."""
    from glove_view import board_to_host
    from label_error import fit_scale, read_slam, relative_motion
    ta, pa, Ra, _ = read_slam(label_tsv, None)
    tb, pb, Rb, _ = read_slam(check_tsv, None)
    t, ia, ib = np.intersect1d(ta, tb, return_indices=True)
    da, db, _, i, _ = relative_motion(t, pa[ia], Ra[ia], pb[ib], Rb[ib], 1.0)
    scale = fit_scale(da, db)
    for _ in range(2):
        inliers = np.linalg.norm(da / scale - db, axis=1) * 1e3 <= drop_mm
        if inliers.sum() >= 30:
            scale = fit_scale(da[inliers], db[inliers])
    mm = np.linalg.norm(da / scale - db, axis=1) * 1e3
    return dict(t_host=board_to_host(np.asarray(t[i], np.int64), clock), mm=mm, scale=float(scale))


def motion_rates(t_ns: np.ndarray, T: np.ndarray, window_s: float = 0.2) -> dict:
    """Speed (mm/s) and turn rate (deg/s) over `window_s`, p95 and max."""
    t = np.asarray(t_ns, float) / 1e9
    j = np.searchsorted(t, t + window_s)
    ok = j < len(t)
    i, j = np.nonzero(ok)[0], j[ok]
    if not len(i):
        return dict(speed_mm_s=None, turn_deg_s=None)
    dt = t[j] - t[i]
    speed = np.linalg.norm(T[j, :3, 3] - T[i, :3, 3], axis=1) * 1e3 / dt
    turn = rotation_angle_deg(np.einsum("nji,njk->nik", T[i, :3, :3], T[j, :3, :3])) / dt
    return dict(speed_mm_s=dict(p95=float(np.percentile(speed, 95)), max=float(speed.max())),
                turn_deg_s=dict(p95=float(np.percentile(turn, 95)), max=float(turn.max())))


def motion_onset(times_ns: np.ndarray, T: np.ndarray, q: np.ndarray, ok: np.ndarray, *, move_mm: float = 8.0,
                 turn_deg: float = 3.0, joint: float = 0.05, hold_s: float = 0.3) -> int | None:
    """Index of the first frame where the hand has left the pose it held at the start mark: the wrist over `move_mm`
    or `turn_deg` from it, or a finger over `joint` of its travel. The held pose is the median of the first `hold_s`.
    None if the hand never leaves it, or was not holding still at the mark (it moved inside `hold_s`)."""
    t = (np.asarray(times_ns, float) - times_ns[0]) / 1e9
    first = ok & (t <= hold_s)
    if first.sum() < 2:
        return None
    p0, q0, R0 = np.median(T[first, :3, 3], axis=0), np.median(q[first], axis=0), T[np.nonzero(first)[0][0], :3, :3]
    moved = np.linalg.norm(T[:, :3, 3] - p0, axis=1) * 1e3 > move_mm
    turned = rotation_angle_deg(np.einsum("ji,njk->nik", R0, T[:, :3, :3])) > turn_deg
    bent = np.abs(q - q0).max(axis=1) > joint
    away = ok & (moved | turned | bent)
    if not away.any():
        return None
    onset = int(np.argmax(away))
    return None if t[onset] <= hold_s else onset


def drift_session(processed: Path, scale: float) -> dict:
    """Plan part 35's drift checks (slam/diagnostics/drift_check.py) on the session's runs: reported, never a drop
    reason, so a failure here is noted and the build goes on."""
    import drift_check
    run = processed / "runs" / LABEL_RUN
    missing = [f for f in ("imu.tsv", "orb.yaml") if not (run / f).is_file()]
    if missing:
        return dict(error=f"{run} has no {' or '.join(missing)}")
    try:
        return drift_check.check_session(run, processed / "runs" / CHECK_RUN, scale)
    except Exception as exc:  # noqa: BLE001
        return dict(error=f"{type(exc).__name__}: {exc}")


def resolve_scale(processed: Path, choice: str) -> tuple[float, dict]:
    """The scale a session's SLAM positions are divided by, and where it came from.
      board     the session's own scale from its board slide (processed/scale.json, slam/diagnostics/scale_check.py
                board on the label run), if that measurement was accepted; else the constant, flagged
      constant  SLAM_SCALE (1.077, the 10-19 arm recordings' median)
      NUMBER    that value
    The stereo-IMU scale moved between sessions (1.012 on scaletest_01 against about 1.06 the day before), so the
    constant is a fallback, not a measurement."""
    if choice == "constant":
        return SLAM_SCALE, dict(source="constant", value=SLAM_SCALE)
    if choice != "board":
        value = float(choice)
        if not 0.5 < value < 2.0:
            raise ValueError(f"--scale {value}: not a plausible SLAM scale")
        return value, dict(source="given", value=value)
    path = Path(processed) / "scale.json"
    if not path.is_file():
        return SLAM_SCALE, dict(source="constant", value=SLAM_SCALE, flagged="no board slide measured for this session")
    m = json.loads(path.read_text())
    keep = {k: m.get(k) for k in ("run", "window_s", "frames_with_board", "scale", "scale_in_plane", "residual_rms_mm",
                                  "reprojection_px_median", "camera_travel_mm", "accepted", "reasons")}
    if m.get("run") != LABEL_RUN:
        return SLAM_SCALE, dict(source="constant", value=SLAM_SCALE, measurement=keep,
                                flagged=f"scale.json is for run {m.get('run')}, not the label run {LABEL_RUN}")
    if not m.get("accepted"):
        return SLAM_SCALE, dict(source="constant", value=SLAM_SCALE, measurement=keep,
                                flagged="board slide not accepted: " + "; ".join(m.get("reasons") or ["no reason given"]))
    return float(m["scale"]), dict(source="board", value=float(m["scale"]), measurement=keep)


# --------------------------------------------------------------------------- build

def build_session(recording: Path, processed: Path, out: Path, *, views=("view0",),
                  frames_cfg: Path | None = None, allow_unmeasured: bool = False, scale: float = SLAM_SCALE,
                  task: str = "pick up the bottle and place it in the bin", include_failed: bool = False,
                  drop_mm: float = DROP_MM, min_check_share: float = MIN_CHECK_SHARE, frame_offset_ms: float = 0.0,
                  pose_offset_ms: float = 0.0, size: int = 224, check_clock: bool = True,
                  scale_info: dict | None = None, start_hold_s: float | None = 0.5) -> dict:
    import cv2
    from glove_view import read_encoders, read_frames, joints_at
    recording, processed, out = Path(recording), Path(processed), Path(out)
    name = recording.name
    sidecar = recording.with_name(name + ".launch")
    glove_dir = processed / "glove"
    views = tuple(views)
    if not views or set(views) - set(VIEWS):
        raise ValueError(f"views must be a non-empty subset of {VIEWS}")
    cfg = hand_frames.load(frames_cfg)
    T_cf, frame_info = hand_frames.glove_camleft_to_fisheye(cfg, allow_unmeasured=allow_unmeasured)
    crops = hand_frames.crops(cfg, "glove")
    demos = load_demos(sidecar / "demos.jsonl")
    extract = json.loads((glove_dir / "extract.json").read_text())
    clock = encoder_clock(extract)
    clock_check = camera_clock_check(processed / "episode" / "derived" / "daemon-s02" / "frames.parquet", clock) \
        if check_clock else "skipped"
    label = slam_track(processed / "runs" / LABEL_RUN / "refined.tsv", clock)
    T_map_fisheye = label["T"].copy()
    T_map_fisheye[:, :3, 3] /= scale
    T_map_fisheye = T_map_fisheye @ T_cf
    poses = PoseTrack(label["t_host"] + int(round(pose_offset_ms * 1e6)), T_map_fisheye)
    check_tsv = processed / "runs" / CHECK_RUN / "refined.tsv"
    cross = cross_disagreement(processed / "runs" / LABEL_RUN / "refined.tsv", check_tsv, clock, drop_mm) \
        if check_tsv.is_file() else None
    drift = drift_session(processed, scale)
    frame_rows = [r for r in read_frames(glove_dir) if int(r["decode_ok"])]
    frame_t = np.array([int(r["t_frame_host_ns"]) for r in frame_rows], np.int64) + int(round(frame_offset_ms * 1e6))
    frame_index = np.array([int(r["frame_index"]) for r in frame_rows], np.int64)
    encoders = read_encoders(glove_dir)
    session_notes = json.loads((sidecar / "session.json").read_text()) if (sidecar / "session.json").is_file() else {}
    daemon_conf = session_notes.get("glove_daemon_conf") or ""
    from glove_view import MAX_ENCODER_GAP_NS
    max_gap_ns = ENCODER_GAP_RT_NS if "--rt-priority" in daemon_conf else MAX_ENCODER_GAP_NS
    encoder_gaps = {j: dict(longest_ms=round(float(np.diff(t).max()) / 1e6, 1) if len(t) > 1 else None,
                            over_50_ms=int((np.diff(t) > 50_000_000).sum())) for j, (t, _) in encoders.items()}
    if any(g["over_50_ms"] for g in encoder_gaps.values()):
        print(f"WARNING: encoder gaps over 50 ms in this session: {encoder_gaps}", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for d in demos:
        r = dict(demo=d["demo"], label=d["label"], start_ns=d["start_ns"], end_ns=d["end_ns"],
                 duration_s=round((d["end_ns"] - d["start_ns"]) / 1e9, 2), reasons=[])
        inside = (frame_t >= d["start_ns"]) & (frame_t <= d["end_ns"])
        times, index = frame_t[inside], frame_index[inside]
        r["frames"] = int(len(times))
        if d["label"] != "keep" and not (include_failed and d["label"] == "failed"):
            r["reasons"].append(f"marked {d['label']}")
        if len(times) < MIN_FRAMES:
            r["reasons"].append(f"only {len(times)} fisheye frames")
            results.append(r)
            continue
        q, ok_q = joints_at(times, encoders, max_gap_ns)
        T, ok_p = poses.at(times, MAX_POSE_GAP_NS)
        # The episode starts `start_hold_s` before the hand leaves its starting hold, not at the key press: every demo
        # then begins from the same kind of still pose, and a replay does not wait through the operator's pause.
        r["start_trimmed_s"] = 0.0
        if start_hold_s is not None:
            onset = motion_onset(times, T, q, ok_q & ok_p)
            if onset is None:
                r["start_hold"] = "not found: the hand moved at the start mark, or never left its pose"
            else:
                first = int(np.searchsorted(times, times[onset] - int(start_hold_s * 1e9)))
                if first > 0:
                    r["start_trimmed_s"] = round(float((times[first] - times[0]) / 1e9), 2)
                    times, index, q, T, ok_q, ok_p = times[first:], index[first:], q[first:], T[first:], ok_q[first:], ok_p[first:]
                    d = dict(d, start_ns=int(times[0]))
                    r.update(episode_start_ns=int(times[0]), frames=int(len(times)))
        r["frames_without_joints"] = int((~ok_q).sum())
        r["frames_without_pose"] = int((~ok_p).sum())
        if (~ok_q).any():
            r["reasons"].append(f"{int((~ok_q).sum())} frames without glove joints")
        if (~ok_p).any():
            r["reasons"].append(f"{int((~ok_p).sum())} frames without a main-map pose")
        if "runs" in drift:    # the checks run on the board's clock; the label run's poses carry both clocks
            import drift_check
            b0, b1 = (int(np.interp(x, label["t_host"], label["t_board"])) for x in (d["start_ns"], d["end_ns"]))
            r["drift"] = drift_check.span_summary(drift, b0, b1)
        if cross is not None:
            w = (cross["t_host"] >= d["start_ns"]) & (cross["t_host"] <= d["end_ns"] - 1_000_000_000)
            expected = max(1, int((d["end_ns"] - d["start_ns"] - 1e9) / 1e9 * 30))     # pairs at about 30 Hz
            r["check_windows"], r["check_share"] = int(w.sum()), round(float(w.sum() / expected), 3)
            r["max_disagreement_mm"] = float(cross["mm"][w].max()) if w.any() else None
            if r["max_disagreement_mm"] is not None and r["max_disagreement_mm"] > drop_mm:
                r["reasons"].append(f"1 s motion differs from ORB stereo's by {r['max_disagreement_mm']:.0f} mm "
                                    f"(over {drop_mm:g})")
            elif w.sum() / expected < min_check_share:
                r["reasons"].append(f"ORB stereo covers {w.sum() / expected:.0%} of the demo's 1 s windows "
                                    f"(need {min_check_share:.0%})")
        else:
            r["reasons"].append(f"no {CHECK_RUN} run: the drop rule cannot vouch for the labels")
        if ok_p.all():
            r["motion"] = motion_rates(times, T)
            m = r["motion"]
            r["flags"] = [f for f, bad in (
                (f"wrist turn {m['turn_deg_s']['max']:.0f} deg/s (arm test covered {WRIST_TURN_DEG_S:g})",
                 m["turn_deg_s"]["max"] is not None and m["turn_deg_s"]["max"] > WRIST_TURN_DEG_S),
                (f"speed {m['speed_mm_s']['max']:.0f} mm/s (teleop default {ARM_SPEED_MM_S:g})",
                 m["speed_mm_s"]["max"] is not None and m["speed_mm_s"]["max"] > ARM_SPEED_MM_S)) if bad]
        if r["reasons"]:
            results.append(r)
            continue
        folder = out / f"{name}_demo{d['demo']:03d}"
        if folder.exists():
            raise FileExistsError(folder)

        def read_view(i: int, view: str, index=index):
            return cv2.imread(str(glove_dir / "frames" / view / f"{int(index[i]):06d}.jpg"))

        meta = build_episode(folder, times, read_view, Track(times, q), Track(times, q), PoseTrack(times, T),
                             crops={v: crops.get(v) for v in views}, size=size,
                             source="glove", task=task, views=views,
                             extra_meta=dict(session=name, demo=d["demo"], demo_label=d["label"],
                                             pose=dict(run=LABEL_RUN, frame="view0 fisheye optical, SLAM map",
                                                       scale_divided=scale, camleft_to_fisheye=frame_info,
                                                       pose_offset_ms=pose_offset_ms),
                                             frame_offset_ms=frame_offset_ms, hand="glove travel (state = target)",
                                             motion=r.get("motion"), flags=r.get("flags", []),
                                             max_disagreement_mm=r.get("max_disagreement_mm"), drift=r.get("drift")))
        r["episode"] = str(folder)
        r["valid_steps"] = meta["valid_steps"]
        results.append(r)

    kept = [r for r in results if "episode" in r]
    from echo.provenance import code_commit
    report = dict(
        session=name, recording=str(recording), processed=str(processed), out=str(out), views=list(views),
        scale_divided=scale,
        scale_source=scale_info or dict(source="given", value=scale), camleft_to_fisheye=frame_info,
        crops={v: crops.get(v) for v in views}, encoder_clock=clock, camera_clock_check=clock_check,
        encoder_daemon=daemon_conf or None, encoder_max_gap_ms=max_gap_ns / 1e6, encoder_gaps=encoder_gaps,
        cross_check=dict(run=CHECK_RUN, scale_onto_label=cross["scale"]) if cross else None,
        drop_mm=drop_mm, min_check_share=min_check_share, frame_offset_ms=frame_offset_ms, pose_offset_ms=pose_offset_ms,
        demos=len(results), kept=len(kept), dropped=len(results) - len(kept),
        kept_by_label={k: sum(1 for r in kept if r["label"] == k) for k in ("keep", "failed")},
        drop_reasons=sorted({x.split(" (")[0] for r in results for x in r["reasons"]}),
        flagged=sum(1 for r in kept if r.get("flags")), results=results, code_commit=code_commit(ROOT))
    if "runs" in drift:
        import drift_check
        drift = drift_check.report(drift)
    report["drift"] = f"{name}_drift.json"
    (out / f"{name}_drift.json").write_text(json.dumps(dict(session=name, **drift), indent=2, default=float) + "\n")
    (out / f"{name}_build.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", type=Path)
    p.add_argument("processed", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--views", nargs="+", choices=VIEWS, default=["view0"],
                   help="views to keep (default view0)")
    p.add_argument("--frames", type=Path, help="default calibration/config/hand_frames.yaml")
    p.add_argument("--allow-unmeasured-frames", action="store_true",
                   help="use an unmeasured camleft-to-fisheye transform (code checks only: the labels are wrong)")
    p.add_argument("--scale", default="board",
                   help="what SLAM positions are divided by: board (default: this session's board slide, processed/scale.json; "
                        f"the constant {SLAM_SCALE} with a flag when there is none), constant ({SLAM_SCALE}), or a number")
    p.add_argument("--start-hold-s", type=float, default=0.5,
                   help="start each episode this long before the hand leaves its starting hold (default 0.5 s); "
                        "negative: start at the key press")
    p.add_argument("--task", default="pick up the bottle and place it in the bin")
    p.add_argument("--include-failed", action="store_true", help="also build demos marked failed")
    p.add_argument("--drop-mm", type=float, default=DROP_MM)
    p.add_argument("--min-check-share", type=float, default=MIN_CHECK_SHARE)
    p.add_argument("--frame-offset-ms", type=float, default=0.0, help="added to the fisheye frame times")
    p.add_argument("--pose-offset-ms", type=float, default=0.0, help="added to SLAM's pose times after mapping")
    a = p.parse_args(argv)
    scale, scale_info = resolve_scale(a.processed, a.scale)
    if scale_info.get("flagged"):
        print(f"WARNING: scale {scale} is the constant, not measured: {scale_info['flagged']}", file=sys.stderr)
    report = build_session(a.recording, a.processed, a.out, views=a.views, frames_cfg=a.frames,
                           allow_unmeasured=a.allow_unmeasured_frames, scale=scale, scale_info=scale_info, task=a.task,
                           start_hold_s=None if a.start_hold_s < 0 else a.start_hold_s,
                           include_failed=a.include_failed, drop_mm=a.drop_mm, min_check_share=a.min_check_share,
                           frame_offset_ms=a.frame_offset_ms, pose_offset_ms=a.pose_offset_ms)
    print(json.dumps({k: report[k] for k in ("session", "scale_divided", "scale_source", "demos", "kept", "dropped", "kept_by_label", "drop_reasons",
                                             "flagged", "camera_clock_check")}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
