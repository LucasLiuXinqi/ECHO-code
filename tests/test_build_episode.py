"""Glove episode builder on a drawn session: code checks only, no real recording.

A made-up fisheye trajectory is turned into what SLAM would report (the board's left camera, through a known mount, with
positions 7.7 % too large, on the board clock); the builder must recover the trajectory, keep the good demos and drop
the failed one and the one where the second backend disagrees.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from learning import frames as hand_frames  # noqa: E402
from learning.build_episode import SLAM_SCALE, build_session, load_demos, motion_onset, resolve_scale  # noqa: E402
from learning.episode import load_episode  # noqa: E402
from learning.poses import mat_from_pose9, mat_from_quat, quat_from_mat, rotation_angle_deg  # noqa: E402

OFFSET_NS = 5_000_000_000            # host = board + this
T0 = 100_000_000_000                 # host time of the session start
SCALE = 1.077


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def true_fisheye(t_s):
    """The fisheye's true pose in the map at t_s (seconds since the start): a slow loop with a turning wrist."""
    T = np.tile(np.eye(4), (len(t_s), 1, 1))
    T[:, 0, 3] = .2 * np.sin(t_s / 4)
    T[:, 1, 3] = .1 * np.cos(t_s / 3)
    T[:, 2, 3] = .05 * t_s / 40
    for k, t in enumerate(t_s):
        T[k, :3, :3] = rot(2, 20 * np.sin(t / 5)) @ rot(0, 10 * np.cos(t / 7))
    return T


T_CF = np.eye(4)
T_CF[:3, :3] = rot(0, -45) @ rot(2, 90)
T_CF[:3, 3] = [.03, -.06, .02]


def write_tsv(path, t_board, T):
    path.parent.mkdir(parents=True, exist_ok=True)
    q = quat_from_mat(T[:, :3, :3])                    # w, x, y, z
    with path.open("w") as f:
        f.write("pair_id\ttimestamp_ns\tmap_id\trevision\tbackend_state\timu_initialized\tpose_valid\tprocessing_ms\t"
                "tx_m\tty_m\ttz_m\tqx\tqy\tqz\tqw\n")
        for k, (t, p, qq) in enumerate(zip(t_board, T[:, :3, 3], q)):
            f.write(f"pair:{k}\t{t}\t0\t3\t2\t1\t1\t10\t{p[0]:.9f}\t{p[1]:.9f}\t{p[2]:.9f}\t"
                    f"{qq[1]:.9f}\t{qq[2]:.9f}\t{qq[3]:.9f}\t{qq[0]:.9f}\n")


def make_session(tmp_path, frames_status="cad"):
    rec = tmp_path / "recordings" / "demo_s1"
    side = rec.with_name("demo_s1.launch")
    proc = tmp_path / "processed" / "demo_s1"
    glove = proc / "glove"
    for d in (rec, side, glove / "frames" / "view0", glove / "frames" / "view1"):
        d.mkdir(parents=True)
    # SLAM at 30 Hz on the board clock: the left camera, positions too large by SCALE.
    t_slam_host = T0 + np.arange(0, 40e9, 1e9 / 30).astype(np.int64)
    s = (t_slam_host - T0) / 1e9
    T_cam = true_fisheye(s) @ np.linalg.inv(T_CF)
    T_cam[:, :3, 3] *= SCALE
    write_tsv(proc / "runs" / "orbinit_stereo_imu" / "refined.tsv", t_slam_host - OFFSET_NS, T_cam)
    # ORB stereo: its own scale, and a 60 mm jump inside demo 3 (22.0 s).
    T_st = T_cam.copy()
    T_st[:, :3, 3] *= .93
    T_st[s >= 22.0, 0, 3] += .06
    write_tsv(proc / "runs" / "orbinit_stereo" / "refined.tsv", t_slam_host - OFFSET_NS, T_st)
    # Board camera receipts: 40 ms after the stamp.
    d = proc / "episode" / "derived" / "daemon-s02"
    d.mkdir(parents=True)
    import pyarrow as pa
    pq.write_table(pa.table({"timestamp_ns": t_slam_host - OFFSET_NS, "host_receive_ns": t_slam_host + 40_000_000}),
                   d / "frames.parquet")
    # Fisheye frames at 25 Hz (host clock), starting 13 ms after the SLAM pairs.
    t_frames = T0 + 13_000_000 + np.arange(0, 39.5e9, 4e7).astype(np.int64)
    rng = np.random.default_rng(0)
    with (glove / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "t_frame_host_ns", "decode_ok"])
        for k, t in enumerate(t_frames):
            w.writerow([k, t, 1])
            for v in ("view0", "view1"):
                cv2.imwrite(str(glove / "frames" / v / f"{k:06d}.jpg"), rng.integers(0, 255, (400, 640, 3), np.uint8))
    # Encoders at 100 Hz: each joint a different slow wave.
    t_enc = T0 + np.arange(0, 40e9, 1e7).astype(np.int64)
    joints = ("thumb", "index_main", "index_tip", "ring_main", "ring_tip")
    with (glove / "encoders.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "t_host_ns", "q"])
        for k, j in enumerate(joints):
            for t in t_enc:
                w.writerow([j, t, f"{.5 + .4 * np.sin((t - T0) / 1e9 / (2 + k)):.6f}"])
    (glove / "extract.json").write_text(json.dumps(dict(clock_mappings=[dict(
        source="glove encoders (enc_daemon)", t0_host_ns=int(T0), offset_ns_at_t0=float(OFFSET_NS), drift_ppm=0.0)])))
    marks = []
    for demo, (a, b), label in ((1, (5, 12), "keep"), (2, (14, 18), "failed"), (3, (20, 27), "keep"),
                                (4, (30, 36), "keep")):
        marks += [dict(event="demo_start", demo=demo, t_host_ns=T0 + int(a * 1e9)),
                  dict(event="demo_end", demo=demo, t_host_ns=T0 + int(b * 1e9)),
                  dict(event="demo_label", demo=demo, label=label, t_host_ns=T0 + int(b * 1e9) + 1)]
    (side / "demos.jsonl").write_text("".join(json.dumps(m) + "\n" for m in marks))
    cfg = dict(glove=dict(camleft_to_fisheye=dict(status=frames_status, source="test", translation_m=T_CF[:3, 3].tolist(),
                                                  rotation_matrix=T_CF[:3, :3].tolist()),
                          crops=dict(view0=None, view1=None)),
               robot=dict(tcp_offset_mm=[0] * 6, mounts={}, crops={}))
    import yaml
    (tmp_path / "frames.yaml").write_text(yaml.safe_dump(cfg))
    return rec, proc, tmp_path / "frames.yaml", t_frames


def test_builder_recovers_the_fisheye_trajectory_and_drops_bad_demos(tmp_path):
    rec, proc, frames_cfg, t_frames = make_session(tmp_path)
    report = build_session(rec, proc, tmp_path / "out", views=("view0",), frames_cfg=frames_cfg)
    by_demo = {r["demo"]: r for r in report["results"]}
    assert report["kept"] == 2 and sorted(r["demo"] for r in report["results"] if "episode" in r) == [1, 4]
    assert by_demo[2]["reasons"] == ["marked failed"]
    assert any("differs from ORB stereo" in x for x in by_demo[3]["reasons"])
    # The jump does not pull the second backend's scale (refitted without windows over 30 mm).
    assert by_demo[1]["max_disagreement_mm"] < 1 and by_demo[3]["max_disagreement_mm"] > 50
    assert report["camera_clock_check"]["arrived_before_stamp_share"] == 0
    assert abs(report["cross_check"]["scale_onto_label"] - 1 / .93) < 1e-3
    meta, steps = load_episode(Path(by_demo[1]["episode"]))
    assert meta["views"] == ["view0"] and steps["valid"].all()
    assert (Path(by_demo[1]["episode"]) / "frames" / "view0").is_dir()
    assert not (Path(by_demo[1]["episode"]) / "frames" / "view1").exists()
    # The stored pose is the true fisheye pose (scale removed, mount applied), up to interpolation between SLAM pairs.
    s = (steps["t_host_ns"] - T0) / 1e9
    T = mat_from_pose9(steps["state"][:, 5:])
    truth = true_fisheye(s)
    assert np.abs(T[:, :3, 3] - truth[:, :3, 3]).max() < 5e-4
    assert rotation_angle_deg(np.swapaxes(T[:, :3, :3], 1, 2) @ truth[:, :3, :3]).max() < .1
    # Hand state and target are the glove travel at the frame times.
    assert np.allclose(steps["state"][:, :5], steps["action"][:, :5])
    assert abs(steps["state"][0, 0] - (.5 + .4 * np.sin(s[0] / 2))) < 1e-3


def test_unmeasured_mount_is_refused_unless_allowed(tmp_path):
    rec, proc, frames_cfg, _ = make_session(tmp_path, frames_status="unmeasured")
    with pytest.raises(hand_frames.UnmeasuredFrame):
        build_session(rec, proc, tmp_path / "out", frames_cfg=frames_cfg)
    report = build_session(rec, proc, tmp_path / "out", frames_cfg=frames_cfg, allow_unmeasured=True)
    assert report["camleft_to_fisheye"]["status"] == "unmeasured"


def test_demo_marks_pair_up_and_skip_unfinished(tmp_path):
    path = tmp_path / "demos.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (
        dict(event="scale_start", t_host_ns=1), dict(event="scale_end", t_host_ns=5, reason="enter"),
        dict(event="demo_start", demo=1, t_host_ns=10), dict(event="demo_end", demo=1, t_host_ns=20),
        dict(event="demo_label", demo=1, label="keep", t_host_ns=21), dict(event="demo_start", demo=2, t_host_ns=30))))
    assert load_demos(path) == [dict(demo=1, start_ns=10, end_ns=20, label="keep")]


def test_the_repo_frames_file_loads_with_the_cad_transforms():
    """Since 2026-11-20 the glove and the forward mounting carry CAD transforms to the shared frame (the xArm flange at
    the adapter plate centre); the down mounting is still unmeasured."""
    cfg = hand_frames.load(None)
    T, info = hand_frames.glove_camleft_to_fisheye(cfg)
    assert info["status"] == "cad" and np.allclose(T[:3, 3] * 1e3, [29.975, 12.73, -78.155], atol=0.01)
    assert np.allclose(T[:3, :3] @ [0, 0, 1], [0, 0.707048, 0.707166], atol=1e-5)      # the lens axis, 45 deg off the flange's
    T, info = hand_frames.robot_tcp_to_fisheye(cfg, "forward")
    assert np.allclose(T, np.eye(4)) and info["status"] == "cad"
    with pytest.raises(hand_frames.UnmeasuredFrame):
        hand_frames.robot_tcp_to_fisheye(cfg, "down")


def test_slam_replay_episode_carries_the_window_through_the_glove_transform(tmp_path):
    """Drawn SLAM poses (code check): the episode's poses are the shared frame's, scaled, starting at the window."""
    from learning import slam_replay_episode as sre
    from learning.runner_core import replay_plan
    t = (1_000_000_000 + np.arange(0, 20e9, 1e9 / 30)).astype(np.int64)
    s = (t - t[0]) / 1e9
    T_cam = np.tile(np.eye(4), (len(t), 1, 1))
    T_cam[:, :3, :3] = [rot(2, 3.0 * x) for x in s]
    T_cam[:, 0, 3], T_cam[:, 2, 3] = 0.05 * s * 1.077, 0.01 * s * 1.077
    write_tsv(tmp_path / "runs" / "r" / "refined.tsv", t, T_cam)
    T_cs, _ = hand_frames.glove_camleft_to_fisheye(hand_frames.load(None))
    t_ns, T = sre.window_poses(tmp_path / "runs" / "r", 5.0, 15.0, T_cs, 1.077, 30.0)
    assert t_ns[0] == 0 and abs(t_ns[-1] / 1e9 - 10.0) < 0.04
    T_true = T_cam.copy(); T_true[:, :3, 3] /= 1.077
    assert np.allclose(T[0], (T_true @ T_cs)[150], atol=1e-6)
    need = sre.demands(t_ns, T, 0.25)
    assert 25 < need["turn_from_start_deg_max"] < 31 and need["up_mm"][1] > 90 and need["speed_mm_s"]["max"] < 20
    sre.write_episode(tmp_path / "ep", t_ns, T, np.zeros(5), dict(source="slam replay"))
    meta, steps = load_episode(tmp_path / "ep")
    plan = replay_plan(steps, np.eye(4), 0, 0.25)                  # the runner's own reader takes it
    assert meta["views"] == [] and plan.end_ns == int(round(t_ns[-1] / 0.25)) and np.allclose(plan.T[0], np.eye(4), atol=1e-6)
    with pytest.raises(ValueError):
        sre.window_poses(tmp_path / "runs" / "r", 5.0, 30.0, T_cs, 1.077, 30.0)
    # A marked section (launch_recording.py --marks): host times to seconds of the run through the camera receipts.
    import pyarrow as pa
    offset, rec = 7_000_000_000, tmp_path / "rec" / "s"
    d = tmp_path / "episode" / "derived" / "daemon-s02"; d.mkdir(parents=True); (tmp_path / "rec" / "s.launch").mkdir(parents=True)
    pq.write_table(pa.table({"timestamp_ns": t, "host_receive_ns": t + offset + 40_000_000}), d / "frames.parquet")
    marks = [dict(event="demo_start", demo=3, t_host_ns=int(t[0] + offset + 6e9)), dict(event="demo_end", demo=3, t_host_ns=int(t[0] + offset + 14e9)),
             dict(event="demo_label", demo=3, label="keep", t_host_ns=int(t[0] + offset + 15e9))]
    (tmp_path / "rec" / "s.launch" / "demos.jsonl").write_text("".join(json.dumps(m) + "\n" for m in marks))
    a, b, info = sre.demo_window(tmp_path / "runs" / "r", rec, 3)
    assert abs(a - 5.96) < 1e-6 and abs(b - 13.96) < 1e-6 and info["label"] == "keep"      # late by the 40 ms receipt delay
    with pytest.raises(ValueError):
        sre.demo_window(tmp_path / "runs" / "r", rec, 4)


def test_gap_limit_follows_the_sessions_daemon_and_gaps_are_reported(tmp_path):
    """A drawn 80 ms hole in one joint: bridged in a session without the real-time daemon, refused in one with it."""
    rec, proc, cfg, _ = make_session(tmp_path)
    enc = proc / "glove" / "encoders.csv"
    rows = list(csv.reader(enc.open()))
    hole = (T0 + int(7.0e9), T0 + int(7.08e9))
    rows = [r for r in rows if not (r[0] == "thumb" and hole[0] < int(r[1]) < hole[1])]
    with enc.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    kw = dict(frames_cfg=cfg, views=("view0",))
    old = build_session(rec, proc, tmp_path / "old", **kw)
    assert old["encoder_max_gap_ms"] == 120 and old["encoder_gaps"]["thumb"]["over_50_ms"] == 1
    assert old["results"][0]["frames_without_joints"] == 0
    (rec.with_name(rec.name + ".launch") / "session.json").write_text(json.dumps(dict(
        glove_daemon_conf="enc_daemon off 9001 --buses 6,7,8,9,10 --rate-hz 100 --rt-priority 10 --status-s 60")))
    new = build_session(rec, proc, tmp_path / "new", **kw)
    assert new["encoder_max_gap_ms"] == 50 and new["results"][0]["frames_without_joints"] > 0
    assert any("without glove joints" in x for x in new["results"][0]["reasons"])


def test_scale_comes_from_an_accepted_board_slide_else_the_constant_with_a_flag(tmp_path):
    assert resolve_scale(tmp_path, "constant") == (SLAM_SCALE, dict(source="constant", value=SLAM_SCALE))
    assert resolve_scale(tmp_path, "1.02")[0] == 1.02
    value, info = resolve_scale(tmp_path, "board")
    assert value == SLAM_SCALE and "no board slide" in info["flagged"]
    good = dict(run="orbinit_stereo_imu", scale=1.012, accepted=True, reasons=[], frames_with_board=349)
    (tmp_path / "scale.json").write_text(json.dumps(good))
    value, info = resolve_scale(tmp_path, "board")
    assert value == 1.012 and info["source"] == "board" and "flagged" not in info and info["measurement"]["frames_with_board"] == 349
    (tmp_path / "scale.json").write_text(json.dumps(dict(good, accepted=False, reasons=["board in 12 frames (need 100)"])))
    value, info = resolve_scale(tmp_path, "board")
    assert value == SLAM_SCALE and "12 frames" in info["flagged"]
    (tmp_path / "scale.json").write_text(json.dumps(dict(good, run="droid")))
    assert resolve_scale(tmp_path, "board")[0] == SLAM_SCALE                    # a scale of another run is not the labels'
    with pytest.raises(ValueError):
        resolve_scale(tmp_path, "10")


def test_board_slide_marks_give_the_scale_window(tmp_path):
    import pyarrow as pa
    from learning import slam_replay_episode as sre
    t = (1_000_000_000 + np.arange(0, 20e9, 1e9 / 30)).astype(np.int64)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    write_tsv(tmp_path / "runs" / "r" / "refined.tsv", t, T)
    offset = 5_000_000_000
    d = tmp_path / "episode" / "derived" / "daemon-s02"; d.mkdir(parents=True); (tmp_path / "rec" / "s.launch").mkdir(parents=True)
    pq.write_table(pa.table({"timestamp_ns": t, "host_receive_ns": t + offset + 50_000_000}), d / "frames.parquet")
    host = lambda s: int(t[0] + offset + s * 1e9)
    marks = [dict(event="scale_start", t_host_ns=host(1)), dict(event="scale_end", t_host_ns=host(2)),      # a first try
             dict(event="scale_start", t_host_ns=host(4)), dict(event="scale_end", t_host_ns=host(12)),
             dict(event="demo_start", demo=1, t_host_ns=host(13))]
    (tmp_path / "rec" / "s.launch" / "demos.jsonl").write_text("".join(json.dumps(m) + "\n" for m in marks))
    a, b, info = sre.scale_window(tmp_path / "runs" / "r", tmp_path / "rec" / "s")
    assert abs(a - 3.95) < 1e-6 and abs(b - 11.95) < 1e-6 and info["slides"] == 2      # the last one, late by the receipt delay
    ws = sre.scale_windows(tmp_path / "runs" / "r", tmp_path / "rec" / "s")
    assert [round(w[0], 2) for w in ws] == [0.95, 3.95] and [w[2]["slide"] for w in ws] == [1, 2]
    (tmp_path / "rec" / "s.launch" / "demos.jsonl").write_text(json.dumps(marks[-1]) + "\n")
    assert sre.scale_window(tmp_path / "runs" / "r", tmp_path / "rec" / "s") is None
    assert sre.scale_windows(tmp_path / "runs" / "r", tmp_path / "rec" / "s") == []


def test_motion_onset_finds_where_the_hand_leaves_its_starting_hold():
    """Drawn frames at 25 Hz: 2 s still, then the wrist moves; or a finger bends first; or no hold at all."""
    t = (np.arange(0, 6, 0.04) * 1e9).astype(np.int64)
    T = np.tile(np.eye(4), (len(t), 1, 1)); q = np.full((len(t), 5), 0.3); ok = np.ones(len(t), bool)
    T[:, 0, 3] = np.clip(t / 1e9 - 2.0, 0, None) * 0.05                          # 50 mm/s after 2 s
    k = motion_onset(t, T, q, ok)
    assert abs(t[k] / 1e9 - 2.16) < 0.05                                           # 8 mm takes 0.16 s at 50 mm/s
    q2 = q.copy(); q2[t > 1.0e9, 1] = 0.5                                          # the index bends at 1 s
    assert abs(t[motion_onset(t, T, q2, ok)] / 1e9 - 1.04) < 0.05
    T3 = T.copy(); T3[:, 0, 3] = t / 1e9 * 0.1                                     # already moving at the mark
    assert motion_onset(t, T3, q, ok) is None
    assert motion_onset(t, np.tile(np.eye(4), (len(t), 1, 1)), q, ok) is None      # never leaves


def test_the_builder_keeps_demos_that_start_moving_at_once_untrimmed(tmp_path):
    """The drawn session's demos move from their first frame: nothing is trimmed, with or without the trim."""
    rec, proc, cfg, _ = make_session(tmp_path)
    report = build_session(rec, proc, tmp_path / "out", frames_cfg=cfg, views=("view0",))
    kept = [r for r in report["results"] if "episode" in r]
    assert kept and all(r["start_trimmed_s"] == 0.0 and "episode_start_ns" not in r for r in kept)
    off = build_session(rec, proc, tmp_path / "out2", frames_cfg=cfg, views=("view0",), start_hold_s=None)
    assert [r["valid_steps"] for r in off["results"] if "episode" in r] == [r["valid_steps"] for r in kept]
