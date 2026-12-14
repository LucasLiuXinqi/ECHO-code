"""Teleop keyboard: only Enter alone toggles the robot, q quits, anything else is ignored."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teleoperation"))
import xarm_slam_teleop as teleop  # noqa: E402


def test_only_enter_alone_toggles_and_q_quits(monkeypatch, capsys):
    r, w = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(r))
    kb = teleop.Keyboard()
    assert kb.poll() is None                                   # nothing typed
    for typed, expected in (("\n", ""), ("q\n", "q"), ("qq\n", "q"), (" Quit\n", "q"), ("a\n", None), ("engage\n", None)):
        os.write(w, typed.encode())
        assert kb.poll() == expected, typed
    assert "ignored 'a'" in capsys.readouterr().out
    os.close(w)
    assert kb.poll() == "q"                                    # end of input quits
