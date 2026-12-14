"""Host clock names: new files say host_monotonic / t_host_ns; files written before 2026-11-03 say jetson and still read.

Plan part 28, decision 1 (2026-11-03). The legacy files here are written by hand in the old layout; these are code checks.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_collection"))
sys.path.insert(0, str(ROOT))

from echo.hostclock import HOST_CLOCK, LEGACY_KEYS, host_keys  # noqa: E402


def test_host_keys_renames_every_legacy_key_and_keeps_the_rest():
    row = {k: i for i, k in enumerate(LEGACY_KEYS)} | {"joint": "thumb", "q": "0.5"}
    out = host_keys(row)
    assert set(out) == set(LEGACY_KEYS.values()) | {"joint", "q"}
    assert all(out[new] == row[old] for old, new in LEGACY_KEYS.items())
    assert not any("jetson" in k for k in out)


def test_host_keys_leaves_new_rows_alone_and_a_new_key_wins():
    new = {"event": "start", "t_host_ns": 5}
    assert host_keys(new) is new
    assert host_keys({"t_jetson_ns": 1, "t_host_ns": 2}) == {"t_host_ns": 2}


def test_glove_view_reads_legacy_steps_frames_and_encoders(tmp_path):
    glove_view = pytest.importorskip("glove_view")
    (tmp_path / "steps.jsonl").write_text(
        json.dumps(dict(event="start", step=0, t_jetson_ns=100)) + "\n" + json.dumps(dict(event="stop", t_jetson_ns=900)) + "\n")
    with (tmp_path / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "v4l2_ns", "dequeue_jetson_ns", "receive_jetson_ns", "t_frame_jetson_ns", "decode_ok"])
        w.writerow([0, 150, 160, 170, 150, 1])
    with (tmp_path / "encoders.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "sequence", "board_ns", "host_receive_jetson_ns", "t_jetson_ns", "raw", "q"])
        w.writerow(["thumb", 1, 10, 210, 200, 2000, "0.25"])
        w.writerow(["thumb", 0, 5, 110, 100, 1990, "0.20"])
    steps = glove_view.load_steps(tmp_path / "steps.jsonl")
    assert [s["t_host_ns"] for s in steps] == [100, 900]
    frames = glove_view.read_frames(tmp_path)
    assert frames[0]["t_frame_host_ns"] == "150" and frames[0]["dequeue_host_ns"] == "160"
    t, q = glove_view.read_encoders(tmp_path)["thumb"]
    assert t.tolist() == [100, 200] and q.tolist() == [0.20, 0.25]          # sorted by time
    assert glove_view.step_of(np.array([150, 950]), steps)[0]["step"] == 0


def test_board_to_host_accepts_a_legacy_clock_mapping():
    glove_view = pytest.importorskip("glove_view")
    clock = dict(offset_ns_at_t0=1000.0, drift_ppm=0.0, t0_jetson_ns=0)
    assert glove_view.board_to_host(np.array([5], np.int64), clock).tolist() == [1005]


def test_recording_host_comes_from_the_episode_not_the_processing_host(tmp_path):
    glove_view = pytest.importorskip("glove_view")
    assert glove_view.recording_host(tmp_path) is None                      # legacy: episode.json without a host
    (tmp_path / "episode.json").write_text(json.dumps(dict(alignment_reference=HOST_CLOCK, host="recorder-1")))
    assert glove_view.recording_host(tmp_path) == "recorder-1"


def test_learning_loads_a_legacy_episode(tmp_path):
    from learning.episode import load_episode, valid_runs
    (tmp_path / "meta.json").write_text(json.dumps(dict(clock="jetson_monotonic")))
    t = np.arange(20, dtype=np.int64) * 100_000_000
    np.savez_compressed(tmp_path / "steps.npz", t_jetson_ns=t, state=np.zeros((20, 14)), action=np.zeros((20, 14)),
                        valid=np.ones(20, bool))
    _, steps = load_episode(tmp_path)
    assert "t_jetson_ns" not in steps and steps["t_host_ns"].tolist() == t.tolist()
    assert valid_runs(steps, fps=10) == [(0, 20)]
