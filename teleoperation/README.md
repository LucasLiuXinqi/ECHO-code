# Teleoperation and replay

| Program | What it does |
| --- | --- |
| `teleop_glove.py` | the glove's joints drive the hand |
| `xarm_slam_teleop.py` | the glove's tracked wrist drives an xArm7 |
| `policy_runner.py --replay EPISODE` | plays a recorded episode on the arm and the hand |
| `hand_pose.py` | moves the hand to a named pose |

All of them only read and log until `--arm` is given (`--hand` too, for the hand during replay).

**Hand.** `scripts/teleop_hand.sh` shows the glove's readings. With `--arm` it drives the servos. Start with the glove open
and move slowly. Ctrl-C ends the run and releases the torque. Missing encoder data, a weak magnet or a failed servo command
also stops it.

**Arm.** Start `scripts/track_live.sh` first and wait until it tracks. Then run `scripts/teleop_arm.sh`, and add `--arm` once
the printed targets look right. `--scale` and `--rot-scale` reduce the motion. The target stays in a box around the start
pose, and joint 7 has its own limit.

**Replay.** `scripts/replay.sh EPISODE` prints and logs the targets. Add `--arm`, then `--hand`. Use `--time-scale 0.5` for the
first run. The episode starts at the robot's current wrist pose, so bring the robot to the same place, relative to the
object, as the glove had.
