#!/usr/bin/env bash
# Live wrist tracking from the glove, sent to teleop_arm.sh. Hold the glove still for the first seconds. Ctrl-C ends it.
# usage: scripts/track_live.sh NAME [live_slam.py arguments]
. "$(dirname "$0")/common.sh"; need ECHO_DATA ECHO_SLAM ECHO_CALIBRATION ECHO_IMU_BIAS ECHO_BOARD_SERIAL
NAME=${1:?usage: track_live.sh NAME}; shift
exec "$PY" "$ECHO/slam/live/live_slam.py" --calibration "$ECHO_CALIBRATION" \
  --runner "$ECHO_SLAM/orb_warm/build/adapter/echo_live_runner" \
  --vocabulary "$ECHO_SLAM/orb_warm/src/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  --imu-warm-start "$ECHO_IMU_BIAS" --features 1200 --out "$ECHO_DATA/live/$NAME" "$@"
