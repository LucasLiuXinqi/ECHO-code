"""Glove demonstration recording: the demo marks the launcher writes. Scripted keys, no hardware."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_collection"))

from launch_recording import ask_task, last_demo, next_session, run_demos, run_scale_step, task_sessions  # noqa: E402


def scripted(keys):
    """read_line stand-in: each item is one line; '' is a timeout; the end of the list is the end of input."""
    keys = list(keys)
    return lambda timeout: keys.pop(0) if keys else None


def run(keys, alive=lambda: True):
    log, t = [], iter(range(100, 10_000, 10))
    result = run_demos(scripted(keys), alive, log.append, say=lambda *a: None, clock=lambda: next(t))
    return result, log


def test_two_demos_kept_and_failed_then_quit():
    result, log = run(["\n", "", "\n", "\n", "\n", "\n", "f\n", "q\n"])
    assert result == "quit"
    assert [(r["event"], r["demo"]) for r in log] == [("demo_start", 1), ("demo_end", 1), ("demo_label", 1),
                                                      ("demo_start", 2), ("demo_end", 2), ("demo_label", 2)]
    assert [r["label"] for r in log if r["event"] == "demo_label"] == ["keep", "failed"]
    times = [r["t_host_ns"] for r in log]
    assert times == sorted(times)


def test_quitting_during_a_demo_discards_it():
    result, log = run(["\n", "q\n"])
    assert result == "quit"
    assert log[-1]["event"] == "demo_label" and log[-1]["label"] == "discard" and "session ended" in log[-1]["reason"]


def test_recorder_stopping_mid_demo_ends_and_discards_it():
    calls = iter([True, True, False])
    result, log = run(["\n"] + [""] * 5, alive=lambda: next(calls, False))
    assert result == "recorder_stopped"
    assert [r["event"] for r in log] == ["demo_start", "demo_end", "demo_label"] and log[-1]["label"] == "discard"


def test_other_keys_neither_start_nor_label():
    result, log = run(["x\n", "\n", "\n", "z\n", "d\n"])
    assert result == "end_of_input"
    assert [r.get("label") for r in log if r["event"] == "demo_label"] == ["discard"]


def test_time_left_is_shown_and_warned_once_per_threshold():
    """Scripted clock: 700 s left at the start, 25 s pass per read (code check, no recorder)."""
    left, said = [700.0], []
    def read_line(timeout, keys=["\n"] + [""] * 23 + ["\n", "\n", "q\n"]):
        left[0] -= 25
        return keys.pop(0) if keys else None
    run_demos(read_line, lambda: True, lambda r: None, say=said.append, clock=lambda: 0, remaining=lambda: left[0],
              name="pick_bottle_03")
    assert "11:40 left" in said[0] and "pick_bottle_03 demo 1" in said[0]
    warnings = [m for m in said if m.startswith("***")]
    # one warning per threshold passed (10, 5, 2, 1 min), at the first 25 s step at or under it, mid-demo too
    assert [m.split()[1] for m in warnings] == ["10:00", "5:00", "1:40", "0:50"]
    prompts = [m for m in said if "ready for" in m]
    assert "may be cut" not in prompts[0] and "may be cut" in prompts[-1]      # the second prompt comes under a minute


def test_under_a_minute_the_prompt_says_a_demo_may_be_cut_and_old_thresholds_stay_silent():
    said = []
    run_demos(scripted(["q\n"]), lambda: True, lambda r: None, say=said.append, remaining=lambda: 45.0)
    assert "may be cut" in said[0] and "0:45 left" in said[0]
    assert not [m for m in said if m.startswith("***")]      # the prompt already says it


def test_session_names_count_up_per_task(tmp_path):
    assert next_session(tmp_path, "pick_bottle") == ("pick_bottle_01", 1)
    for name in ("pick_bottle_01", "pick_bottle_01.launch", "pick_bottle_02.launch", "wipe_07", "pilot", "notes.txt"):
        (tmp_path / name).mkdir()
    assert task_sessions(tmp_path)["pick_bottle"] == [1, 2] and task_sessions(tmp_path)["wipe"] == [7]
    assert next_session(tmp_path, "pick_bottle") == ("pick_bottle_03", 3)     # a failed launch (02) keeps its number
    assert next_session(tmp_path, "wipe")[0] == "wipe_08" and next_session(tmp_path, "new-task")[0] == "new-task_01"
    for bad in ("pick_bottle_03", "a b", "../x", ""):
        try: next_session(tmp_path, bad)
        except ValueError: continue
        raise AssertionError(bad)


def test_ask_task_offers_the_last_task_and_repeats_on_a_bad_name(tmp_path):
    import os
    for i, name in enumerate(("wipe_01.launch", "pick_bottle_01.launch")):
        (tmp_path / name).mkdir(); os.utime(tmp_path / name, (1000 + i, 1000 + i))
    answers, prompts = iter(["bad name", ""]), []
    assert ask_task(tmp_path, ask=lambda q: prompts.append(q) or next(answers), say=lambda *a: None) == "pick_bottle"
    assert "[Enter = pick_bottle]" in prompts[0] and len(prompts) == 2


def test_a_tasks_demo_numbers_count_on_from_its_earlier_sessions(tmp_path):
    for name, demos in (("pick_bottle_01", [1, 2, 3]), ("pick_bottle_02", [4, 5]), ("pick_bottle_long_01", [40]), ("wipe_01", [9])):
        (tmp_path / f"{name}.launch").mkdir()
        (tmp_path / f"{name}.launch" / "demos.jsonl").write_text(
            "".join('{"event": "demo_start", "demo": %d, "t_host_ns": 1}\n' % d for d in demos))
    (tmp_path / "pick_bottle_03.launch").mkdir()                                # this session: no marks yet
    assert last_demo(tmp_path, "pick_bottle") == 5 and last_demo(tmp_path, "new") == 0
    log, said = [], []
    run_demos(scripted(["\n", "\n", "\n", "q\n"]), lambda: True, log.append, say=said.append, clock=lambda: 0,
              name="pick_bottle", first=last_demo(tmp_path, "pick_bottle") + 1)
    assert {r["demo"] for r in log} == {6} and "ready for pick_bottle demo 6" in said[0]


def test_board_slide_step_marks_start_and_end_and_can_be_skipped():
    """The scale step before the demos (scripted keys; code check)."""
    t = iter(range(100, 10_000, 10))
    log = []
    assert run_scale_step(scripted(["x\n", "\n", "", "\n"]), lambda: True, log.append, say=lambda *a: None, clock=lambda: next(t)) == "done"
    assert [r["event"] for r in log] == ["scale_start", "scale_end"] and log[0]["t_host_ns"] < log[1]["t_host_ns"]
    log = []
    assert run_scale_step(scripted(["s\n"]), lambda: True, log.append, say=lambda *a: None, clock=lambda: 1) == "skipped"
    assert [r["event"] for r in log] == ["scale_skipped"]
    log = []
    assert run_scale_step(scripted(["q\n"]), lambda: True, log.append, say=lambda *a: None) == "quit" and log == []
    log = []
    assert run_scale_step(scripted(["\n", "q\n"]), lambda: True, log.append, say=lambda *a: None, clock=lambda: 1) == "quit"
    assert [r["event"] for r in log] == ["scale_start", "scale_end"]          # an ended slide is still closed in the marks


def test_the_end_board_slide_is_marked_as_the_end_one():
    """After the demos the launcher asks for a second slide; its marks say phase end (scripted keys; code check)."""
    log = []
    said = []
    assert run_scale_step(scripted(["\n", "\n"]), lambda: True, log.append, say=said.append, clock=lambda: 1, phase="end") == "done"
    assert [(r["event"], r["phase"]) for r in log] == [("scale_start", "end"), ("scale_end", "end")]
    assert "END BOARD SLIDE" in said[0]
