#!/usr/bin/env bash
# read_joints.sh - Print all 5 glove encoder positions as 0.0~1.0
#
# Reads the calibration endpoints from hand_encoder_endpoints.yaml, polls the
# AS5600 raw angles via adb, and maps each to normalised 0~1 (open=0, closed=1).
# Updates in-place on a single line at ~10Hz.
set -uo pipefail

# Default to the endpoints written by calibrate_glove.py. Resolved relative to
# this script so it works from any clone; ECHO_CALIBRATION_OUTPUT overrides where
# calibration results live, matching echo/config.py.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${ECHO_CALIBRATION_OUTPUT:-$HERE/../output}"
CONFIG="${1:-$OUTPUT_DIR/glove_encoder_endpoints.yaml}"
RATE=10

[[ -f "$CONFIG" ]] || {
  echo "calibration not found: $CONFIG" >&2
  echo "Run ./calibrate_glove.py first, or pass a path as the first argument." >&2
  exit 1
}

command -v adb >/dev/null || { echo "adb not found" >&2; exit 1; }
adb devices | grep -qw device || { echo "no adb device attached" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 not found" >&2; exit 1; }

# Extract joint config (name, bus, open_raw, closed_raw) from yaml
eval "$(python3 -c "
import yaml, sys
cfg = yaml.safe_load(open('$CONFIG'))
encs = cfg['encoders']
mapping = cfg.get('mapping', [])
names = [m['name'] for m in mapping] if mapping else sorted(encs.keys())
buses = []
opens = []
closes = []
jnames = []
for n in names:
    e = encs[n]
    jnames.append(n)
    buses.append(str(e['bus']))
    opens.append(str(e['open_raw']))
    closes.append(str(e['closed_raw']))
print(f'JOINTS=({\" \".join(jnames)})')
print(f'BUSES=({\" \".join(buses)})')
print(f'OPENS=({\" \".join(opens)})')
print(f'CLOSES=({\" \".join(closes)})')
")"

NUM=${#JOINTS[@]}
SLEEP_US=$(( 1000000 / RATE ))

FIFO_DIR=$(mktemp -d)
FIFO="$FIFO_DIR/enc"
mkfifo "$FIFO"
ADB_PID=""

cleanup() {
  trap - EXIT INT TERM
  printf '\n'
  [[ -n "$ADB_PID" ]] && kill "$ADB_PID" 2>/dev/null
  rm -rf "$FIFO_DIR"
}
trap cleanup EXIT INT TERM

BUS_LIST="${BUSES[*]}"
adb shell '
  while true; do
    line=""
    for b in '"$BUS_LIST"'; do
      w=$(i2cget -y $b 0x36 0x0c w 2>/dev/null)
      if [ -z "$w" ]; then
        line="$line -1"
      else
        raw=$(( ((w & 0x0f) << 8) | ((w >> 8) & 0xff) ))
        line="$line $raw"
      fi
    done
    echo "$line"
    usleep '"$SLEEP_US"'
  done
' > "$FIFO" 2>/dev/null &
ADB_PID=$!

# Header
hdr=""
for ((i=0; i<NUM; i++)); do
  hdr="$hdr$(printf "%12s" "${JOINTS[$i]}")"
done
echo "$hdr" >&2

while read -r rec; do
  rec=${rec//$'\r'/}
  [[ -z "$rec" ]] && continue
  # shellcheck disable=SC2086
  set -- $rec
  out=""
  for ((i=0; i<NUM; i++)); do
    raw=${1:--1}; shift || true
    if [[ "$raw" == "-1" ]]; then
      out="$out$(printf "%12s" "ERR")"
      continue
    fi
    open_r=${OPENS[$i]}
    close_r=${CLOSES[$i]}
    delta=$(( close_r - open_r ))
    if (( delta > 2048 )); then delta=$(( delta - 4096 )); fi
    if (( delta < -2048 )); then delta=$(( delta + 4096 )); fi
    off=$(( raw - open_r ))
    if (( off > 2048 )); then off=$(( off - 4096 )); fi
    if (( off < -2048 )); then off=$(( off + 4096 )); fi
    if (( delta == 0 )); then
      out="$out$(printf "%12s" "N/A")"
      continue
    fi
    # u = off / delta, scaled to 0.000~1.000, clamped
    # bash integer math: multiply by 1000 first
    u1000=$(( off * 1000 / delta ))
    (( u1000 < 0 )) && u1000=0
    (( u1000 > 1000 )) && u1000=1000
    whole=$(( u1000 / 1000 ))
    frac=$(( u1000 % 1000 ))
    out="$out$(printf "%9s.%03d" "$whole" "$frac")"
  done
  printf '\r%s\033[K' "$out"
done < "$FIFO"
wait "$ADB_PID" 2>/dev/null
