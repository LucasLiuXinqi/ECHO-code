"""Guided glove-view launcher: protocol, step prompting and the encoder preflight (no hardware)."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "data_collection"))
sys.path.insert(0, str(HERE.parents[0]))

import record_glove_view as launcher  # noqa: E402
from echo.encoder_stream import EncoderSample  # noqa: E402

ENDPOINTS = dict(thumb=dict(bus=7, open_raw=3816, closed_raw=3357),
                 ring_main=dict(bus=8, open_raw=2380, closed_raw=3269))


def sample(bus, raw, status=0x67, read_ok=True):
    return EncoderSample(stream_id=0, sequence=1, timestamp_us=1, encoder_id=bus, raw_counts=raw, status=status,
                         read_ok=read_ok)


def test_protocol_starts_and_ends_with_sync_and_holds_out_the_combinations():
    steps = [s for s, *_ in launcher.PROTOCOL]
    assert len(steps) == len(set(steps))
    kinds = {s: k for s, _, _, k, _ in launcher.PROTOCOL}
    holdout = {s: h for s, _, _, _, h in launcher.PROTOCOL}
    assert kinds[steps[0]] == kinds[steps[-1]] == "sync"
    assert all(holdout[s] for s, k in kinds.items() if k in ("sync", "combo"))
    assert not any(holdout[s] for s, k in kinds.items() if k in ("sweep", "grasp"))
    # Plan part 31: fingers-together frames must also train the table (air grasps, no object), and others test it.
    assert "grasp" in kinds.values() and "combo" in kinds.values()
    grasp = next(i for s, _, i, k, _ in launcher.PROTOCOL if k == "grasp")
    assert "NO object" in grasp
    labels = " ".join(label for step, label, _, kind, _ in launcher.PROTOCOL if kind == "sweep")
    assert all(word in labels for word in ("index main", "index tip", "ring main", "ring tip", "thumb"))


def run(inputs, alive_for=10**9):
    feed = iter(inputs)
    logged, said = [], []
    calls = {"alive": 0}
    def alive():
        calls["alive"] += 1
        return calls["alive"] <= alive_for
    clock = iter(range(1000, 10**6, 7))
    result = launcher.run_steps(lambda timeout: next(feed, None), alive, logged.append, said.append,
                                clock=lambda: next(clock))
    return result, logged, said


def test_every_enter_starts_the_next_step_and_the_last_stops():
    n = len(launcher.PROTOCOL)
    result, logged, _ = run(["", "\n"] * (n + 1))         # timeouts in between are ignored
    assert result == "done"
    starts = [r for r in logged if r["event"] == "start"]
    assert [r["step"] for r in starts] == [s for s, *_ in launcher.PROTOCOL]
    assert logged[-1]["event"] == "stop" and logged[-1]["reason"] == "done"
    times = [r["t_host_ns"] for r in logged]
    assert times == sorted(times)
    assert all({"kind", "holdout", "label"} <= set(r) for r in starts)


def test_the_screen_shows_the_step_being_recorded():
    result, logged, said = run(["\n"] * 3)
    starts = [r for r in logged if r["event"] == "start"]
    assert said[0].startswith("\nFirst step [sync flicks]")
    assert "NOW step 1/" in said[1] and "[sync flicks]" in said[1] and "next: [open, wrist turns]" in said[1]
    assert "NOW step 2/" in said[2] and "[open, wrist turns]" in said[2] and starts[1]["label"] == "open, wrist turns"


def test_keys_typed_ahead_are_dropped_before_each_wait():
    flushed = []
    feed = iter(["\n"] * (len(launcher.PROTOCOL) + 1))
    launcher.run_steps(lambda timeout: next(feed, None), lambda: True, lambda r: None, lambda s: None,
                       flush=lambda: flushed.append(1))
    assert len(flushed) == len(launcher.PROTOCOL) + 1


def test_q_stops_and_logs_why():
    result, logged, _ = run(["\n", "\n", "q\n"])
    assert result == "quit" and [r["event"] for r in logged] == ["start", "start", "stop"]
    assert logged[-1]["reason"] == "quit"


def test_a_stopped_recorder_ends_the_prompts():
    result, logged, _ = run(["\n"] * 50, alive_for=3)
    assert result == "recorder_stopped" and logged[-1] == dict(event="stop", reason="recorder_stopped",
                                                                t_host_ns=logged[-1]["t_host_ns"])


def test_encoder_check_accepts_calibrated_readings():
    lines, errors = launcher.check_encoders({7: sample(7, 3800), 8: sample(8, 2400)}, ENDPOINTS)
    assert not errors and len(lines) == 2 and all("CAL" in l for l in lines)


def test_encoder_check_rejects_missing_unhealthy_and_mirrored():
    _, errors = launcher.check_encoders({8: sample(8, 4095 - 2400)}, ENDPOINTS)
    assert any("thumb" in e and "no sample" in e for e in errors)
    assert any("ring_main" in e and "mirrored" in e for e in errors)
    _, errors = launcher.check_encoders({7: sample(7, 3800, status=0x07), 8: sample(8, 2400)}, ENDPOINTS)
    assert any("magnet" in e for e in errors)
    _, errors = launcher.check_encoders({7: sample(7, 3800), 8: sample(8, 4095 - 2400)}, ENDPOINTS, allow_mirrored=True)
    assert not errors


def test_preview_of_a_camera_that_sends_nothing_times_out(tmp_path):
    helper = tmp_path / "silent_helper"
    helper.write_text("#!/bin/sh\nexec sleep 30\n")      # opens, never sends a frame
    helper.chmod(0o755)
    import pytest
    with pytest.raises(RuntimeError, match="sends nothing; unplug and replug"):
        launcher.grab_preview(tmp_path / "video", helper, tmp_path, timeout_s=.5)


def test_a_view_of_vertical_stripes_is_not_a_picture():
    # 2026-10-29: the glove fisheye's view1 sent only vertical stripes for a whole teleop-view recording
    import numpy as np
    import cv2
    rng = np.random.default_rng(0)
    picture = cv2.GaussianBlur(rng.integers(0, 255, (400, 640, 3), dtype=np.uint8), (0, 0), 6)
    cv2.circle(picture, (320, 200), 150, (40, 160, 230), -1)
    stripes = np.repeat(rng.integers(0, 255, (1, 640, 3), dtype=np.uint8), 400, axis=0)
    assert launcher.striped_views(np.hstack([picture, picture])) == []
    assert launcher.striped_views(np.hstack([picture, stripes])) == ["view1"]
    assert launcher.striped_views(np.hstack([np.zeros_like(picture), picture])) == []     # a covered lens is no stripe



