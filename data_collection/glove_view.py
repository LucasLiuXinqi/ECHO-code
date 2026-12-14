#!/usr/bin/env python3
"""Glove-view recordings: per-view fisheye frames and the glove's encoder table on one clock.

    glove_view.py extract EPISODE OUT   per-view frames + mapped encoder table; clocks documented

Every time value names its clock. The reference is the recording host's CLOCK_MONOTONIC (`host_monotonic`, the
episode's alignment reference; `jetson_monotonic` in recordings made before 2026-11-03, read through
echo.hostclock.host_keys): receipts, V4L2 frame stamps (when the flags say so) and protocol steps are on it; the
encoder daemon's board clock is mapped onto it from the receipts.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from echo.as5600 import COUNTS_PER_REV, direction_state, magnet_healthy, normalize  # noqa: E402
from echo.hostclock import HOST_CLOCK, host_keys  # noqa: E402
JOINTS = ("thumb", "index_main", "index_tip", "ring_main", "ring_tip")
HAND_COLOURS = ("skin", "green")

UMI_TOPIC = "/echo/umi/packed"
ENCODER_PREFIX = "/echo/encoders/"
RECEIPT_TOPIC = "/echo/capture/receipt"
VIEWS = ("view0", "view1")
#: V4L2 buffer flags (linux/videodev2.h).
V4L2_TIMESTAMP_MASK, V4L2_TIMESTAMP_MONOTONIC = 0xE000, 0x2000
V4L2_TSTAMP_SRC_MASK, V4L2_TSTAMP_SRC_SOE = 0x70000, 0x10000
#: A frame stamp more than this before its helper dequeue is not a plausible V4L2 stamp.
MAX_DEQUEUE_LAG_NS = 500_000_000
#: Encoder samples further apart than this around a frame leave the frame without joints; up to it the joints are
#: interpolated linearly. 120 ms since 2026-11-16 (50 ms before): with the board cameras streaming, the encoder
#: daemon stalls 50-115 ms about once a second (one 2026-11 recording: 12.8 % of frames had no joints at 50 ms, none at 120 ms).
#: Measured by opening gaps in well-sampled stretches of that recording: across 120 ms the worst error inside the gap
#: is 0.001 of the travel at the median, 0.012 at p90, 0.046 at p99 (max 0.12); half a table bin (0.0625) in 0.4 %.
MAX_ENCODER_GAP_NS = 120_000_000
#: Gaps over this are counted in the build report and marked in the inspection video ("interpolated").
STEADY_ENCODER_GAP_NS = 50_000_000
#: Raw files of the board's own sources (record_episode.py names files by source): stereo video and the IMU daemon.
BOARD_FILES = ("board_", "imu_daemon_")


# --------------------------------------------------------------------------- helpers

def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def percentiles(values, qs=(0, 50, 95, 99, 100)) -> dict:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return {f"p{q}": float(np.percentile(values, q)) for q in qs}


def recording_host(episode: Path) -> str | None:
    """The host that recorded the episode (its CLOCK_MONOTONIC is the reference), from episode.json; None for
    recordings made before 2026-11-03, which do not name it (the Jetson, or the workstation for teleop views)."""
    manifest = Path(episode) / "episode.json"
    return json.loads(manifest.read_text()).get("host") if manifest.exists() else None


def launch_dir(episode: Path) -> Path:
    """The launcher's sidecar folder (`<episode>.launch`), where steps and the glove calibration live."""
    return episode.with_name(episode.name + ".launch")


def recorded_hand_colour(sidecar: Path) -> str:
    """The hand colour the launcher recorded in session.json; "skin" (bare hand) for recordings made before
    2026-11-09, when the launcher did not record one."""
    path = Path(sidecar) / "session.json"
    colour = json.loads(path.read_text()).get("hand_colour", "skin") if path.exists() else "skin"
    if colour not in HAND_COLOURS:
        raise ValueError(f"{path}: hand_colour {colour!r} is not one of {HAND_COLOURS}")
    return colour


def load_endpoints(path: Path) -> dict:
    import yaml
    encoders = yaml.safe_load(Path(path).read_text())["encoders"]
    return {name: dict(bus=int(r["bus"]), open_raw=int(r["open_raw"]), closed_raw=int(r["closed_raw"]))
            for name, r in encoders.items()}


def load_steps(path: Path | None) -> list[dict]:
    if path is None or not Path(path).exists():
        return []
    return [host_keys(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def step_of(times_ns: np.ndarray, steps: list[dict]) -> list[dict | None]:
    """The protocol step each time falls in (the last step started before it, none after stop)."""
    starts = [s for s in steps if s.get("event") == "start"]
    stops = [s["t_host_ns"] for s in steps if s.get("event") == "stop"]
    stop_ns = min(stops) if stops else None
    begin = np.array([s["t_host_ns"] for s in starts], np.int64)
    out = []
    for t in times_ns:
        if not len(begin) or t < begin[0] or (stop_ns is not None and t >= stop_ns):
            out.append(None)
            continue
        out.append(starts[int(np.searchsorted(begin, t, side="right")) - 1])
    return out


def mcap_messages(path: Path):
    from mcap.reader import make_reader
    with path.open("rb") as f:
        for _schema, channel, message in make_reader(f, validate_crcs=True).iter_messages(log_time_order=False):
            yield channel.topic, message


# --------------------------------------------------------------------------- clocks

def fit_board_clock(board_ns: np.ndarray, host_ns: np.ndarray, window_ns: int = 1_000_000_000) -> dict:
    """Map the encoder board's CLOCK_MONOTONIC onto the recording host's from per-sample receipts.

    host receive - board stamp = clock offset + transport delay, so the smallest values seen
    in each 1 s window trace the offset; a straight line through those minima also follows
    drift. Windows whose minimum sits well above the line (a congested second) are dropped
    and the line refitted. Known bias: late by the minimum transport delay (unknown, >= 0).
    """
    board_ns = np.asarray(board_ns, np.int64)
    host_ns = np.asarray(host_ns, np.int64)
    offset = (host_ns - board_ns).astype(np.int64)
    t0 = int(host_ns.min())
    window = (host_ns - t0) // window_ns
    order = np.lexsort((offset, window))
    w_sorted = window[order]
    first = np.r_[True, w_sorted[1:] != w_sorted[:-1]]
    pick = order[first]                                    # the minimum-offset sample of each window
    t_w = (host_ns[pick] - t0).astype(float)
    off_w = offset[pick].astype(float)
    keep = np.ones(len(pick), bool)
    for _ in range(2):
        if keep.sum() >= 2:
            b, a = np.polyfit(t_w[keep], off_w[keep], 1)
        else:
            b, a = 0.0, float(np.median(off_w))
        resid = off_w - (a + b * t_w)
        mad = np.median(np.abs(resid[keep] - np.median(resid[keep]))) + 1e3
        keep = resid <= np.median(resid[keep]) + 3 * 1.4826 * mad
    latency = offset - (a + b * (host_ns - t0))
    return dict(
        source="glove encoders (enc_daemon)", source_clock="board CLOCK_MONOTONIC (encoder_board_monotonic_unmapped)",
        target_clock=HOST_CLOCK,
        method="linear fit to the per-1 s minima of host_receive_ns - board_ns, congested windows dropped",
        known_bias="late by the minimum transport delay (unknown, >= 0)",
        t0_host_ns=t0, offset_ns_at_t0=float(a), drift_ppm=float(b * 1e6),
        windows=int(len(pick)), windows_kept=int(keep.sum()),
        envelope_residual_us=percentiles(np.abs(resid[keep]) / 1e3),
        transport_delay_above_envelope_ms=percentiles(latency / 1e6))


def board_to_host(board_ns: np.ndarray, clock: dict) -> np.ndarray:
    clock = host_keys(clock)                         # a clock mapping saved before 2026-11-03 says t0_jetson_ns
    a, b, t0 = clock["offset_ns_at_t0"], clock["drift_ppm"] / 1e6, clock["t0_host_ns"]
    approx = board_ns + a
    return np.round(board_ns + a + b * (approx - t0)).astype(np.int64)


def joints_at(times_ns: np.ndarray, encoders: dict[str, tuple[np.ndarray, np.ndarray]],
              max_gap_ns: int = MAX_ENCODER_GAP_NS) -> tuple[np.ndarray, np.ndarray]:
    """(N, 5) joints in JOINTS order at `times_ns` (linear between samples) and a valid flag.

    `encoders[joint] = (t_host_ns sorted, q)` with NaN for unusable samples; a frame is valid
    when every joint has usable samples on both sides no more than `max_gap_ns` apart.
    """
    times_ns = np.asarray(times_ns, np.int64)
    q = np.full((len(times_ns), len(JOINTS)), np.nan)
    valid = np.ones(len(times_ns), bool)
    for k, joint in enumerate(JOINTS):
        t, v = encoders[joint]
        ok = np.isfinite(v)
        t, v = t[ok], v[ok]
        if len(t) < 2:
            valid[:] = False
            continue
        nxt = np.searchsorted(t, times_ns, side="left")
        exact = (nxt < len(t)) & (t[np.minimum(nxt, len(t) - 1)] == times_ns)
        prv = np.where(exact, nxt, nxt - 1)
        inside = (prv >= 0) & (nxt < len(t))
        gap = np.where(inside, t[np.minimum(nxt, len(t) - 1)] - t[np.maximum(prv, 0)], np.iinfo(np.int64).max)
        good = inside & (gap <= max_gap_ns)
        q[:, k] = np.interp(times_ns, t, v)
        valid &= good
    q[~valid] = np.nan
    return q, valid


# --------------------------------------------------------------------------- extract

STEPS_CLOCK = dict(source="protocol steps (launcher)", source_clock=HOST_CLOCK, target_clock=HOST_CLOCK,
                   method="identity", known_bias="operator reaction to the prompt")


def decode_frames(raw: list[Path], topic: str, out: Path, steps: list[dict], *, view_width: int = 640,
                  jpeg_quality: int = 90, frame_receipts: dict | None = None) -> tuple[list[dict], dict, dict]:
    """Decode one fisheye topic into per-view JPEGs and write frames.csv (and steps.jsonl).

    Returns the frame rows, a frames summary and the fisheye clock mapping. A frame's time on the
    reference clock is its V4L2 stamp when the flags say CLOCK_MONOTONIC and it lies plausibly
    before the helper's dequeue, else the dequeue time (later than exposure; flagged).
    """
    import cv2
    from capture_core import capture_type
    Sample, _ = capture_type()
    frame_receipts = frame_receipts or {}
    for v in VIEWS:
        (out / "frames" / v).mkdir(parents=True, exist_ok=True)
    rows = []
    for path in raw:
        for message_topic, message in mcap_messages(path):
            if message_topic != topic:
                continue
            m = Sample.FromString(message.data)
            meta = json.loads(m.metadata_json or "{}")
            flags = int(meta.get("timestamp_flags", 0))
            width, height = int(meta.get("width", 0)), int(meta.get("height", 0))
            index = len(rows)
            img = None
            if width and height:
                half = width // 2
                reduce = 4 if half >= 4 * view_width else 2 if half >= 2 * view_width else 1
                mode = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[reduce]
                img = cv2.imdecode(np.frombuffer(m.payload, np.uint8), mode)
            ok = img is not None
            if ok:
                view_height = round(height * view_width / (width / 2))
                mid = img.shape[1] // 2
                for v, half_img in zip(VIEWS, (img[:, :mid], img[:, mid:])):
                    if half_img.shape[1] != view_width:
                        half_img = cv2.resize(half_img, (view_width, view_height), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(out / "frames" / v / f"{index:06d}.jpg"), half_img,
                                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rows.append(dict(
                frame_index=index, source_sequence=int(m.source_sequence), v4l2_ns=int(m.source_timestamp_ns),
                dequeue_host_ns=int(meta.get("helper_dequeue_ns", 0)),
                receive_host_ns=int(frame_receipts.get(int(m.source_sequence), 0)),
                stamp_monotonic=int(flags & V4L2_TIMESTAMP_MASK == V4L2_TIMESTAMP_MONOTONIC),
                stamp_source="start_of_exposure" if flags & V4L2_TSTAMP_SRC_MASK == V4L2_TSTAMP_SRC_SOE else "end_of_frame",
                decode_ok=int(ok)))
    if not rows:
        raise ValueError(f"no fisheye frames on {topic}")
    stamps = np.array([r["v4l2_ns"] for r in rows], np.int64)
    dequeue = np.array([r["dequeue_host_ns"] for r in rows], np.int64)
    lag = dequeue - stamps
    monotonic = np.array([r["stamp_monotonic"] for r in rows], bool)
    plausible = monotonic & (lag > 0) & (lag < MAX_DEQUEUE_LAG_NS)
    for r, good in zip(rows, plausible):
        r["t_frame_host_ns"] = r["v4l2_ns"] if good else r["dequeue_host_ns"]
        r["frame_time_source"] = "v4l2_stamp" if good else "helper_dequeue_fallback"
    labels = step_of(np.array([r["t_frame_host_ns"] for r in rows], np.int64), steps)
    for r, s in zip(rows, labels):
        r["step"] = "" if s is None else s["step"]
    with (out / "frames.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if steps:
        (out / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    seqs = np.array([r["source_sequence"] for r in rows], np.int64)
    gaps = np.diff(seqs)
    intervals = np.diff(stamps) / 1e6
    frame_view = None
    first_ok = next((r["frame_index"] for r in rows if r["decode_ok"]), None)
    if first_ok is not None:
        frame_view = list(cv2.imread(str(out / "frames" / "view0" / f"{first_ok:06d}.jpg")).shape[:2])
    summary = dict(total=len(rows), decoded=int(sum(r["decode_ok"] for r in rows)),
                   dropped_by_sequence=int((gaps[gaps > 1] - 1).sum()) if len(gaps) else 0,
                   sequence_regressions=int((gaps <= 0).sum()) if len(gaps) else 0,
                   interval_ms=percentiles(intervals), view_size_hw=frame_view)
    clock = dict(source=f"fisheye frames on {topic} (V4L2 buffer timestamp)", source_clock="V4L2 timestamp",
                 target_clock=HOST_CLOCK, method="identity when the V4L2 flags say CLOCK_MONOTONIC",
                 known_bias="driver-labelled start of exposure, not verified; measured by `sync`",
                 frames_with_monotonic_flag=int(monotonic.sum()), frames_plausible=int(plausible.sum()),
                 frames_on_dequeue_fallback=int((~plausible).sum()), dequeue_minus_stamp_ms=percentiles(lag / 1e6),
                 stamp_source=sorted({r["stamp_source"] for r in rows}))
    return rows, summary, clock


def extract(episode: Path, out: Path, *, view_width: int = 640, endpoints_path: Path | None = None,
            steps_path: Path | None = None, jpeg_quality: int = 90) -> dict:
    """Decode the episode into per-view JPEGs and tables. Writes frames.csv, encoders.csv,
    steps.jsonl (copy) and extract.json, which lists every clock mapping."""
    from capture_core import capture_type
    from echo.encoder_stream import decode_frame
    episode, out = Path(episode), Path(out)
    # A glove_demo session also holds the board's video and IMU files: they carry nothing read here, and
    # each message's receipt sits in its own file, so they are skipped.
    raw = [f for f in sorted((episode / "raw").glob("*.mcap")) if not f.name.startswith(BOARD_FILES)]
    if not raw:
        raise FileNotFoundError(f"no raw MCAP files in {episode / 'raw'}")
    sidecar = launch_dir(episode)
    endpoints_path = Path(endpoints_path) if endpoints_path else sidecar / "glove_encoder_endpoints.yaml"
    endpoints = load_endpoints(endpoints_path)
    missing = sorted(set(JOINTS) - set(endpoints))
    if missing:
        raise ValueError(f"glove calibration {endpoints_path} lacks {missing}")
    steps_path = Path(steps_path) if steps_path else sidecar / "steps.jsonl"
    steps = load_steps(steps_path)
    hand_colour = recorded_hand_colour(sidecar)
    out.mkdir(parents=True, exist_ok=True)
    Sample, _ = capture_type()

    # Pass 1: encoder samples and receipts (every file but the fisheye stream's).
    receipts: dict[tuple[str, int], int] = {}
    samples = []                                     # (joint, sequence, board_ns, raw, status, read_ok)
    frame_receipts: dict[int, int] = {}
    for path in raw:
        for topic, message in mcap_messages(path):
            if topic == RECEIPT_TOPIC:
                r = Sample.FromString(message.data)
                if r.stream_id.startswith(ENCODER_PREFIX):
                    receipts[(r.stream_id, r.source_sequence)] = r.host_receive_ns
                elif r.stream_id == UMI_TOPIC:
                    frame_receipts[r.source_sequence] = r.host_receive_ns
            elif topic.startswith(ENCODER_PREFIX):
                s = decode_frame(Sample.FromString(message.data).payload)
                samples.append((topic[len(ENCODER_PREFIX):], s.sequence, s.timestamp_us * 1000, s.raw_counts,
                                s.status, s.read_ok))
    if not samples:
        raise ValueError("episode holds no glove encoder samples")
    host = np.array([receipts.get((ENCODER_PREFIX + j, seq), -1) for j, seq, *_ in samples], np.int64)
    if (host < 0).any():
        raise ValueError(f"{int((host < 0).sum())} encoder samples have no receipt")
    board = np.array([s[2] for s in samples], np.int64)
    clock = fit_board_clock(board, host)
    t_host = board_to_host(board, clock)

    joint_stats = {}
    with (out / "encoders.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "sequence", "board_ns", "host_receive_ns", "t_host_ns", "raw", "status",
                    "read_ok", "state", "q"])
        for (joint, seq, board_ns, raw_counts, status, read_ok), hrx, tj in zip(samples, host, t_host):
            if joint not in endpoints:
                continue
            e = endpoints[joint]
            healthy = bool(read_ok) and 0 <= raw_counts < COUNTS_PER_REV and magnet_healthy(status)
            state = direction_state(raw_counts, e["open_raw"], e["closed_raw"]) if healthy else "BAD"
            if state == "CAL":
                q = normalize(raw_counts, e["open_raw"], e["closed_raw"])
            elif state == "MIRROR":                  # DIR flip: every reading is 4095 - raw, exactly
                q = normalize(COUNTS_PER_REV - 1 - raw_counts, e["open_raw"], e["closed_raw"])
            else:
                q = float("nan")
            st = joint_stats.setdefault(joint, dict(samples=0, CAL=0, MIRROR=0, **{"?": 0}, BAD=0, sequence_gaps=0,
                                                    last_sequence=None))
            st["samples"] += 1
            st[state] += 1
            if st["last_sequence"] is not None and seq != st["last_sequence"] + 1:
                st["sequence_gaps"] += 1
            st["last_sequence"] = seq
            w.writerow([joint, seq, board_ns, int(hrx), int(tj), raw_counts, status, int(bool(read_ok)), state,
                        f"{q:.6f}"])
    for st in joint_stats.values():
        st.pop("last_sequence")

    # Pass 2: fisheye frames, decoded once into per-view JPEGs.
    rows, frames_summary, fisheye_clock = decode_frames(raw, UMI_TOPIC, out, steps, view_width=view_width,
                                                        jpeg_quality=jpeg_quality, frame_receipts=frame_receipts)
    summary = dict(
        episode=str(episode), endpoints=str(endpoints_path), steps_file=str(steps_path) if steps else None,
        reference_clock=HOST_CLOCK, recording_host=recording_host(episode), hand_colour=hand_colour,
        clock_mappings=[clock, fisheye_clock, STEPS_CLOCK],
        frames=frames_summary, encoders=joint_stats, steps_started=len([s for s in steps if s.get("event") == "start"]))
    write_json(out / "extract.json", summary)
    return summary


# --------------------------------------------------------------------------- tables

def read_frames(out: Path) -> list[dict]:
    with (Path(out) / "frames.csv").open() as f:
        return [host_keys(r) for r in csv.DictReader(f)]


def read_encoders(out: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    data: dict[str, tuple[list, list]] = {j: ([], []) for j in JOINTS}
    with (Path(out) / "encoders.csv").open() as f:
        for r in map(host_keys, csv.DictReader(f)):
            if r["joint"] in data:
                data[r["joint"]][0].append(int(r["t_host_ns"]))
                data[r["joint"]][1].append(float(r["q"]))
    result = {}
    for j, (t, q) in data.items():
        t, q = np.array(t, np.int64), np.array(q, float)
        order = np.argsort(t, kind="stable")
        result[j] = (t[order], q[order])
    return result



def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("episode", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--view-width", type=int, default=640)
    e.add_argument("--glove-mapping", type=Path, help="default: <episode>.launch/glove_encoder_endpoints.yaml")
    e.add_argument("--steps", type=Path, help="default: <episode>.launch/steps.jsonl")
    a = p.parse_args(argv)
    result = extract(a.episode, a.out, view_width=a.view_width, endpoints_path=a.glove_mapping, steps_path=a.steps)
    print(json.dumps(dict(frames=result["frames"], encoder_clock=result["clock_mappings"][0]), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
