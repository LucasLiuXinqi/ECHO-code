#!/usr/bin/env python3
"""A pose-only aligned episode from a window of a SLAM run, for an open-loop replay on the arm with
teleoperation/policy_runner.py --replay (no images, the hand held at one target).

The pose label is built as learning/build_episode.py builds a demo's: SLAM's left-camera pose, positions divided by
the SLAM scale, carried to the shared frame by calibration/config/hand_frames.yaml's glove transform. A session with
board cameras and IMU alone is enough; nothing here reads a fisheye or an encoder.

Also prints what the replay asks of the arm when it starts at the window's first pose: the excursion from the start
along the start pose's own axes is not known without the arm's start pose, so it is given in the SLAM map's level
frame (z up) relative to the first pose, with the turn from the first orientation and the speeds at --time-scale.

usage: slam_replay_episode.py RUN_DIR OUT_EPISODE --start S --end S [--scale 1.077] [--rate 30] [--hand 0,0,0,0,0]
       slam_replay_episode.py RUN_DIR OUT_EPISODE --demo N [--recording REC] [--trim-start S] [--trim-end S]
  RUN_DIR holds refined.tsv (scripts/process_demo.sh); --start / --end are seconds from the run's first pose.
  --demo N takes the window from the marks of a recording made with launch_recording.py --marks (or a glove_demo
  session): REC.launch/demos.jsonl, on the recording host's clock. The board's clock is tied to it through the board
  cameras' receipts (RUN_DIR/../../episode/derived/daemon-s02/frames.parquet): a frame is received a transport delay
  after its stamp, so the window sits a few tens of ms late; --trim-start / --trim-end cut seconds off its ends.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slam" / "arm_groundtruth"))

from learning import frames as hand_frames  # noqa: E402
from learning.poses import interpolate_poses, pose9_from_mat, rotation_angle_deg  # noqa: E402

MAX_POSE_GAP_S = 0.1


def window_poses(run_dir: Path, start_s: float, end_s: float, T_cam_shared: np.ndarray, scale: float, rate: float):
    """Times (ns from the window's start) and shared-frame poses in the map (N, 4, 4), resampled at `rate`."""
    from label_error import read_slam
    t, p, R, _ = read_slam(Path(run_dir) / "refined.tsv", None)
    s = (t - t[0]) / 1e9
    keep = (s >= start_s - 0.5) & (s <= end_s + 0.5)
    if keep.sum() < 2 or s[keep][0] > start_s or s[keep][-1] < end_s:
        raise ValueError(f"the run has no main-map poses covering {start_s}-{end_s} s (it spans 0-{s[-1]:.1f} s)")
    gap = np.diff(s[keep]).max()
    if gap > MAX_POSE_GAP_S:
        raise ValueError(f"a pose gap of {gap:.2f} s inside the window: pick a window without lost tracking")
    T = np.tile(np.eye(4), (int(keep.sum()), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R[keep], p[keep] / scale
    T = T @ T_cam_shared
    grid = np.arange(start_s, end_s + 1e-9, 1.0 / rate)
    return np.round((grid - start_s) * 1e9).astype(np.int64), interpolate_poses(grid, s[keep], T)


def read_marks(recording: Path) -> list[dict]:
    path = Path(recording).with_name(Path(recording).name + ".launch") / "demos.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def marks_clock(run_dir: Path):
    """host time (ns) -> seconds from the run's first pose, through the board cameras' receipts, and how."""
    import pyarrow.parquet as pq
    from label_error import read_slam
    table = pq.read_table(Path(run_dir).resolve().parent.parent / "episode" / "derived" / "daemon-s02" / "frames.parquet",
                          columns=["timestamp_ns", "host_receive_ns"]).to_pydict()
    delay = np.array([h - t for t, h in zip(table["timestamp_ns"], table["host_receive_ns"]) if h is not None], float)
    if not len(delay):
        raise ValueError("the board camera frames carry no receipt times: the marks cannot be placed on the board's clock")
    offset = float(np.percentile(delay, 1))                 # host minus board, plus the shortest transport delay
    t0 = int(read_slam(Path(run_dir) / "refined.tsv", None)[0][0])
    return (lambda host_ns: (host_ns - offset - t0) / 1e9), dict(host_minus_board_ns=offset,
                                                                receipt_delay_spread_ms=float(np.percentile(delay, 50) - offset) / 1e6)


def demo_window(run_dir: Path, recording: Path, demo: int) -> tuple[float, float, dict]:
    """Start and end of marked demo `demo`, in seconds from the run's first pose, and how they were found."""
    marks = read_marks(recording)
    start = [m["t_host_ns"] for m in marks if m["event"] == "demo_start" and m["demo"] == demo]
    end = [m["t_host_ns"] for m in marks if m["event"] == "demo_end" and m["demo"] == demo]
    label = [m["label"] for m in marks if m["event"] == "demo_label" and m["demo"] == demo]
    if not start or not end:
        have = sorted({m["demo"] for m in marks if m["event"] == "demo_start"})
        raise ValueError(f"no finished demo {demo} in the marks (demos started: {have})")
    to_s, info = marks_clock(run_dir)
    return to_s(start[0]), to_s(end[0]), dict(info, demo=demo, label=label[0] if label else None)


def scale_windows(run_dir: Path, recording: Path) -> list[tuple[float, float, dict]]:
    """Every finished board slide (scale_start / scale_end marks), in seconds from the run's first pose, in recording
    order, each with its phase ("start", "end", or None for marks before phases were written)."""
    marks = read_marks(recording)
    pairs, start = [], None
    for m in marks:
        if m["event"] == "scale_start":
            start = m
        elif m["event"] == "scale_end" and start is not None:
            pairs.append((start["t_host_ns"], m["t_host_ns"], start.get("phase"))); start = None
    if not pairs:
        return []
    to_s, info = marks_clock(run_dir)
    return [(to_s(a), to_s(b), dict(info, phase=ph, slide=k + 1, slides=len(pairs))) for k, (a, b, ph) in enumerate(pairs)]


def scale_window(run_dir: Path, recording: Path) -> tuple[float, float, dict] | None:
    """The session's board slide (the recorder's scale_start / scale_end marks; the last finished one), in seconds from
    the run's first pose; None if the session has none."""
    marks = read_marks(recording)
    pairs, start = [], None
    for m in marks:
        if m["event"] == "scale_start":
            start = m["t_host_ns"]
        elif m["event"] == "scale_end" and start is not None:
            pairs.append((start, m["t_host_ns"])); start = None
    if not pairs:
        return None
    to_s, info = marks_clock(run_dir)
    return to_s(pairs[-1][0]), to_s(pairs[-1][1]), dict(info, slides=len(pairs))


def demands(t_ns: np.ndarray, T: np.ndarray, time_scale: float) -> dict:
    """What the path asks for: excursion from the first pose in the map's level axes (mm; z up), the largest turn from
    the first orientation, and speeds at `time_scale`."""
    d = (T[:, :3, 3] - T[0, :3, 3]) * 1e3
    dt = np.diff(t_ns) / 1e9 / time_scale
    speed = np.linalg.norm(np.diff(d, axis=0), axis=1) / dt
    turn = rotation_angle_deg(np.einsum("ji,njk->nik", T[0, :3, :3], T[:, :3, :3]))
    rate = rotation_angle_deg(np.einsum("nji,njk->nik", T[:-1, :3, :3], T[1:, :3, :3])) / dt
    return dict(seconds=float(t_ns[-1] / 1e9), seconds_at_time_scale=float(t_ns[-1] / 1e9 / time_scale),
                path_m=float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum() / 1e3),
                map_xyz_mm=dict(min=d.min(0).round(0).tolist(), max=d.max(0).round(0).tolist()),
                up_mm=[float(d[:, 2].min()), float(d[:, 2].max())],
                turn_from_start_deg_max=float(turn.max()),
                speed_mm_s=dict(p95=float(np.percentile(speed, 95)), max=float(speed.max())),
                turn_rate_deg_s=dict(p95=float(np.percentile(rate, 95)), max=float(rate.max())), time_scale=time_scale)


def write_episode(out: Path, t_ns: np.ndarray, T: np.ndarray, hand: np.ndarray, meta: dict) -> None:
    """steps.npz and meta.json as learning/episode.py's, without frames: state = action = hand + pose."""
    out.mkdir(parents=True)
    rows = np.concatenate([np.tile(hand, (len(t_ns), 1)), pose9_from_mat(T)], axis=1)
    np.savez_compressed(out / "steps.npz", t_host_ns=t_ns, state=rows, action=rows, valid=np.ones(len(t_ns), bool))
    (out / "meta.json").write_text(json.dumps(dict(meta, views=[], steps=int(len(t_ns)), valid_steps=int(len(t_ns))), indent=2) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--start", type=float); p.add_argument("--end", type=float)
    p.add_argument("--demo", type=int, help="take the window from marked demo N (REC.launch/demos.jsonl)")
    p.add_argument("--recording", type=Path, help="the raw recording (default $ECHO_DATA/recordings/slam/SESSION)")
    p.add_argument("--trim-start", type=float, default=0.0); p.add_argument("--trim-end", type=float, default=0.0)
    p.add_argument("--scale", type=float, default=1.077, help="SLAM scale the positions are divided by")
    p.add_argument("--rate", type=float, default=30.0)
    p.add_argument("--hand", default="0,0,0,0,0", help="the five hand targets held through the replay (travel 0..1)")
    p.add_argument("--time-scale", type=float, default=0.25, help="only for the printed speeds")
    p.add_argument("--frames", type=Path, help="default calibration/config/hand_frames.yaml")
    a = p.parse_args(argv)
    if a.out.exists():
        p.error(f"{a.out} exists")
    marked = None
    if a.demo is not None:
        rec = a.recording or Path("$ECHO_DATA/recordings/slam") / a.run_dir.resolve().parent.parent.name
        a.start, a.end, marked = demo_window(a.run_dir, rec, a.demo)
        a.start, a.end = a.start + a.trim_start, a.end - a.trim_end
        print(f"demo {a.demo} ({marked['label']}): {a.start:.2f} to {a.end:.2f} s of the run", file=sys.stderr)
    elif a.start is None or a.end is None:
        p.error("give --start and --end, or --demo")
    cfg = hand_frames.load(a.frames)
    T_cs, info = hand_frames.glove_camleft_to_fisheye(cfg)
    t_ns, T = window_poses(a.run_dir, a.start, a.end, T_cs, a.scale, a.rate)
    need = demands(t_ns, T, a.time_scale)
    write_episode(a.out, t_ns, T, np.array([float(v) for v in a.hand.split(",")]), dict(
        source="slam replay", session=a.run_dir.resolve().parent.parent.name, demo=None, run=a.run_dir.name,
        window_s=[a.start, a.end], marked=marked, fps=a.rate, scale_divided=a.scale, camleft_to_shared=info, demands=need,
        pose=dict(frame="shared frame (hand_frames.yaml glove transform), SLAM map"), hand="held at one target"))
    print(json.dumps(need, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
