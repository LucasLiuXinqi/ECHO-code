#!/usr/bin/env bash
# Turn recorded sessions into episodes: import, wrist tracking (with and without the IMU), glove data, episodes.
# Finished steps are kept, so a second run repeats only what failed.
# usage: scripts/process_demo.sh NAME...           result: $ECHO_DATA/processed/NAME/episodes
. "$(dirname "$0")/common.sh"; need ECHO_DATA ECHO_SLAM ECHO_CALIBRATION
INIT="$ECHO_SLAM/orb_init"
track() {   # track NAME_OF_RUN MODE [arguments]: ORB-SLAM3 can crash on a run, so try three times
  local out="$P/runs/$1" mode=$2 k; local label=$1; shift 2
  [ -f "$out/quality.json" ] && return 0
  for k in 1 2 3; do
    rm -rf "$out"
    if nice "$PY" "$ECHO/data_collection/run_slam.py" "$EP/derived/daemon-s02" "$out" --mode "$mode" --allow-unaccepted-calibration \
        --timeout-s 2400 --runner "$INIT/build/adapter/echo_orb_runner" \
        --vocabulary "$INIT/src/ORB_SLAM3/Vocabulary/ORBvoc.txt" "$@" > "$P/logs/$label.log" 2>&1; then
      echo "$N: $label done"; return 0
    fi
  done
  echo "$N: $label failed, see $P/logs/$label.log" >&2; return 1
}
[ $# -gt 0 ] || { echo "usage: process_demo.sh NAME..." >&2; exit 2; }
for N in "$@"; do
  SRC="$ECHO_DATA/recordings/glove_demo/$N"; P="$ECHO_DATA/processed/$N"; EP="$P/episode"
  [ -f "$SRC.launch/COMPLETE" ] || { echo "$N: not a complete recording ($SRC)" >&2; exit 1; }
  mkdir -p "$P/runs" "$P/logs"
  [ -d "$EP" ] || cp -al "$SRC" "$EP" 2>/dev/null || { rm -rf "$EP"; cp -a "$SRC" "$EP"; }
  ln -sfn "$SRC.launch" "$P/episode.launch"              # the recorder's board record, read by the import
  # shellcheck disable=SC2086
  [ -f "$EP/derived/daemon-s02/processing.json" ] || nice "$PY" "$ECHO/data_collection/import_board.py" "$EP" \
    --processing-id daemon-s02 --calibration "$ECHO_CALIBRATION" ${ECHO_IMPORT_ARGS:-} > "$P/logs/import.log" 2>&1
  track orbinit_stereo_imu stereo_imu --imu-noise-scale 10 & A=$!
  track orbinit_stereo stereo & B=$!
  wait $A; wait $B
  [ -f "$P/glove/extract.json" ] || nice "$PY" "$ECHO/data_collection/glove_view.py" extract "$SRC" "$P/glove" > "$P/logs/glove.log" 2>&1
  [ -f "$P/scale.json" ] || nice "$PY" "$ECHO/slam/diagnostics/scale_check.py" board "$P/runs/orbinit_stereo_imu" \
    --recording "$SRC" --json "$P/scale.json" > "$P/logs/scale.log" 2>&1 || echo "$N: no measured scale, the default is used"
  [ -d "$P/episodes" ] && { echo "$N: episodes exist, move them away to rebuild"; continue; }
  # shellcheck disable=SC2086
  nice "$PY" "$ECHO/learning/build_episode.py" "$SRC" "$P" "$P/episodes" --views view0 view1 ${ECHO_BUILD_ARGS:-} \
    2>&1 | tee "$P/logs/episodes.log" | tail -n 30
done
