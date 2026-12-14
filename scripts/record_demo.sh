#!/usr/bin/env bash
# Record a session of demonstrations with the glove. No robot needed. See data_collection/README.md.
# usage: scripts/record_demo.sh [--task TASK] [--seconds 1200] [launch_recording.py arguments]
. "$(dirname "$0")/common.sh"; need ECHO_DATA ECHO_BOARD_SERIAL ECHO_FISHEYE
D="$ECHO_DATA/recordings/glove_demo"; mkdir -p "$D"
case " $* " in *" --task "*|*" --output "*) ;; *) set -- --task "$@" ;; esac
exec "$PY" -u "$ECHO/data_collection/launch_recording.py" --profile glove_demo --seconds 1200 --task-dir "$D" \
  --umi-device "$ECHO_FISHEYE" "$@"
