"""Step-by-step replay clock (Enter proceeds to the next step). Code checks, no robot."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning.runner_core import StepClock  # noqa: E402

S = 1_000_000_000


def test_nothing_moves_before_the_first_enter():
    c = StepClock(10 * S, 3 * S)
    assert c.advance(5 * S) is None and c.cursor == 0 and c.steps == 4


def test_each_enter_plays_one_step_and_stops_at_its_end():
    c = StepClock(10 * S, 3 * S)
    assert c.enter() == "step" and c.step == 1
    assert c.advance(2 * S) is None and c.cursor == 2 * S
    assert c.advance(2 * S) == "step done" and c.cursor == 3 * S      # stops at the step's end, not 4 s
    assert c.advance(S) is None and c.cursor == 3 * S                 # holds until the next Enter
    assert c.enter() == "step" and c.step == 2
    c.advance(10 * S)
    assert c.cursor == 6 * S


def test_enter_while_playing_pauses_and_the_next_resumes_the_same_step():
    c = StepClock(10 * S, 3 * S)
    c.enter(); c.advance(S)
    assert c.enter() == "paused" and not c.playing
    c.advance(S)
    assert c.cursor == S
    assert c.enter() == "resumed" and c.step == 1
    assert c.advance(5 * S) == "step done" and c.cursor == 3 * S


def test_the_last_step_is_short_and_ends_the_replay():
    c = StepClock(10 * S, 3 * S)
    for _ in range(3):
        c.enter(); c.advance(3 * S)
    assert c.enter() == "step" and c.step == 4
    assert c.advance(3 * S) == "end" and c.cursor == 10 * S and c.finished
    assert c.enter() == "finished"


def test_bad_steps_are_refused():
    with pytest.raises(ValueError):
        StepClock(10 * S, 0)
