#!/usr/bin/env bash
# The glove's joints drive the hand. Reads and logs only, unless --arm is given.
# usage: scripts/teleop_hand.sh [teleop_glove.py arguments]
. "$(dirname "$0")/common.sh"; need ECHO_DATA
mkdir -p "$ECHO_DATA/teleop_logs"; T=$(date +%Y%m%d_%H%M%S)
exec "$PY" -u "$ECHO/teleoperation/teleop_glove.py" --encoder-log "$ECHO_DATA/teleop_logs/glove_$T.csv" \
  --log "$ECHO_DATA/teleop_logs/hand_$T.csv" "$@"
