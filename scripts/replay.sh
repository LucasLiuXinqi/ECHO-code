#!/usr/bin/env bash
# Play a recorded episode on the arm and the hand. Prints and logs only, unless --arm and --hand are given.
# usage: scripts/replay.sh EPISODE [policy_runner.py arguments]     e.g. --time-scale 0.5 --arm --hand
. "$(dirname "$0")/common.sh"; need ECHO_DATA ECHO_XARM_IP
EPISODE=${1:?usage: replay.sh EPISODE}; shift
export ECHO_POLICY_LOGS="$ECHO_DATA/replay_logs"; mkdir -p "$ECHO_POLICY_LOGS"
export ECHO_ARM_SITE="${ECHO_ARM_SITE:-$ECHO_DATA/teleop_logs/arm_site.json}"
exec "$PY" -u "$ECHO/teleoperation/policy_runner.py" --replay "$EPISODE" "$@"
