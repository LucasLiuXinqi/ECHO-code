#!/usr/bin/env python3
"""Move the robot hand to one pose and hold it: open, a grasp, five travel values, or a moment of a recorded demo.

The pose is in glove travel (0 = open, 1 = closed; thumb, index_main, index_tip, ring_main, ring_tip) and goes to the
servos exactly as a replay's hand targets do (teleoperation/policy_runner.py's RobotHand: the teleop's lookups, stall
guards and temperature watchdog). The hand ramps there from where it is over --seconds, then holds with torque on
until Enter (q + Enter also quits); torque is released at the end. The arm is not touched.

usage (the workstation; nothing else on the hand bus):
  hand_pose.py open                          # every joint to 0; released after 1 s (--hold keeps it)
  hand_pose.py grasp                         # the hold of glovereplaytest_02 demo 5: 0.82, 0.28, 0.33, 0.15, 0.56
  hand_pose.py 0.8,0.3,0.3,0.2,0.6           # thumb, index_main, index_tip, ring_main, ring_tip
  hand_pose.py --episode EPISODE --at 8.0    # the demo's hand targets 8.0 s into the episode
  add --dry to print the servo counts without moving anything
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "data_collection")]

JOINT_ORDER = ("thumb", "index_main", "index_tip", "ring_main", "ring_tip")
PRESETS = {"open": (0.0, 0.0, 0.0, 0.0, 0.0),
           "grasp": (0.82, 0.28, 0.33, 0.15, 0.56)}      # glovereplaytest_02 demo 5, the hold on the ball


def parse_pose(text: str | None, episode: Path | None, at_s: float | None) -> np.ndarray:
    if episode is not None:
        with np.load(Path(episode) / "steps.npz") as s:
            t = (s["t_host_ns"] - s["t_host_ns"][0]) / 1e9
            k = int(np.argmin(np.abs(t - (at_s or 0.0))))
            return np.asarray(s["action"][k, :5], float)
    if text in PRESETS:
        return np.array(PRESETS[text], float)
    values = [float(v) for v in (text or "").split(",")]
    if len(values) != 5 or not all(0.0 <= v <= 1.0 for v in values):
        raise ValueError("a pose is open, grasp, or five travel values 0..1: thumb,index_main,index_tip,ring_main,ring_tip")
    return np.array(values, float)


def ramp(start: np.ndarray, goal: np.ndarray, fraction: float) -> np.ndarray:
    """From `start` to `goal`, eased (no jump in speed at either end)."""
    f = float(np.clip(fraction, 0.0, 1.0))
    return start + (goal - start) * (3 * f * f - 2 * f * f * f)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pose", nargs="?", help="open | grasp | t,im,it,rm,rt")
    p.add_argument("--episode", type=Path); p.add_argument("--at", type=float, help="seconds into --episode")
    p.add_argument("--seconds", type=float, default=2.0, help="time to reach the pose (default 2 s)")
    p.add_argument("--hold", action="store_true", help="open: keep holding until Enter instead of releasing after 1 s")
    p.add_argument("--dry", action="store_true", help="read the hand and print the counts; nothing is written")
    p.add_argument("--rate", type=float, default=50.0)
    a = p.parse_args(argv)
    if (a.pose is None) == (a.episode is None):
        p.error("give a pose, or --episode with --at")
    try:
        goal = parse_pose(a.pose, a.episode, a.at)
    except ValueError as exc:
        p.error(str(exc))
    if not 0.2 <= a.seconds <= 20:
        p.error("--seconds 0.2 to 20")
    from policy_runner import RobotHand
    import xarm_slam_teleop as tele
    hand = RobotHand(move=not a.dry, rate=a.rate)
    try:
        hand.read()
        start = hand.travel()
        print("joints        " + "  ".join(f"{j:>10}" for j in JOINT_ORDER))
        print("now (travel)  " + "  ".join(f"{v:10.2f}" for v in start))
        print("goal (travel) " + "  ".join(f"{v:10.2f}" for v in goal))
        counts = hand.targets_for(goal)
        print("goal (counts) " + "  ".join(f"{counts[j]:10d}" for j in JOINT_ORDER))
        if a.dry:
            print("dry: nothing sent")
            return 0
        release_after = None if (a.pose != "open" or a.hold) else 1.0
        print(f"moving over {a.seconds:g} s; " + ("releasing 1 s after it arrives" if release_after else "holding: Enter releases the hand"), flush=True)
        kb, t0, period, arrived = tele.Keyboard(), time.monotonic(), 1.0 / a.rate, None
        while True:
            tick = time.monotonic()
            key = kb.poll()
            if key in ("", "q"):
                break
            hand.read()
            f = (tick - t0) / a.seconds
            hand.command(ramp(start, goal, f), tick)
            if f >= 1.0 and arrived is None:
                arrived = tick
                print("there  (travel) " + "  ".join(f"{v:10.2f}" for v in hand.travel()), flush=True)
            if arrived is not None and release_after is not None and tick - arrived >= release_after:
                break
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
        hand.read()
        print("end    (travel) " + "  ".join(f"{v:10.2f}" for v in hand.travel()) + "   torque released", flush=True)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        hand.close()


if __name__ == "__main__":
    raise SystemExit(main())
