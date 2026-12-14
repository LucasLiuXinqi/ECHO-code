#!/usr/bin/env bash
# The glove's tracked wrist drives an xArm7. Start track_live.sh first. Prints targets only, unless --arm is given.
# usage: scripts/teleop_arm.sh [xarm_slam_teleop.py arguments]     e.g. --arm --scale 0.5
. "$(dirname "$0")/common.sh"; need ECHO_DATA
case " $* " in *" --arm "*) need ECHO_XARM_IP ;; esac
mkdir -p "$ECHO_DATA/teleop_logs"
exec "$PY" -u "$ECHO/teleoperation/xarm_slam_teleop.py" --log "$ECHO_DATA/teleop_logs" "$@"
