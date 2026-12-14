#!/usr/bin/env bash
# scan_encoders.sh - Auto-discover AS5600 encoders on the sensor board and
# stream their readings.
#
# The AS5600 has a FIXED i2c address (0x36) with no address-select pins, so two
# encoders can never share a bus: discovery is "which of the board's i2c buses
# answers at 0x36". We scan every /dev/i2c-* on the board, confirm each hit
# really looks like an AS5600 (see is-it-an-AS5600 note below), then poll.
#
# The poll loop runs ENTIRELY on the board inside a single `adb shell`. Doing a
# separate `adb shell i2cget` per sample costs ~50ms of ADB round-trip and caps
# you near 3Hz; keeping the loop remote holds a clean 10Hz+. Data comes back as
# a stdout stream. Stopping the host script closes that stream, and the remote
# loop dies on the resulting write error -- no stray process left on the board.
#
#:USAGE
# Usage: scan_encoders.sh [options]
#
#   (no args)          scan, then stream all encoders live until Ctrl-C
#   --scan-only        just report which buses have encoders + magnet health
#   --once             one reading of each encoder, then exit
#   --rate HZ          sample rate, default 10 (achievable rate drops as you
#                      add encoders: ~5Hz with 5 attached)
#   --csv              machine-readable stream to stdout, columns:
#                      host_unix_s,bus,raw,deg,mag,agc,status,magnet_ok
#   --buses "5 6"      skip discovery and poll exactly these buses
#
# Columns: raw 0-4095 = 360deg | mag = field magnitude | agc = gain
#          (LOW agc = strong field / magnet close, HIGH = weak / far)
# Flags:   ! no magnet   w too weak/far   s too strong/close
#:END
set -uo pipefail

RATE=10
MODE=stream
BUSES=""
CSV=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rate)      RATE="$2"; shift 2 ;;
    --once)      MODE=once; shift ;;
    --scan-only) MODE=scan; shift ;;
    --buses)     BUSES="$2"; shift 2 ;;
    --csv)       CSV=1; shift ;;
    -h|--help)   sed -n '/^#:USAGE/,/^#:END/p' "$0" | sed '1d;$d;s/^# \?//'; exit 0 ;;
    *) echo "unknown arg: $1 (try --help)" >&2; exit 2 ;;
  esac
done

command -v adb >/dev/null || { echo "adb not found" >&2; exit 1; }
adb devices | grep -qw device || { echo "no adb device attached" >&2; exit 1; }

# ---- discovery -------------------------------------------------------------
# Confirming it's an AS5600 and not some other chip that happens to live at 0x36
# (a MAX17048 fuel gauge does, for one): read STATUS(0x0b) + RAW_ANGLE(0x0c/0x0d)
# and require the raw angle's high nibble to be clear, since the angle is 12-bit
# so bits 12-15 of the hi byte always read 0. Cheap, and rules out most impostors.
if [[ -z "$BUSES" ]]; then
  echo "Scanning board i2c buses for AS5600 @ 0x36 ..." >&2
  BUSES=$(adb shell '
    found=""
    for d in /dev/i2c-*; do
      b=${d#/dev/i2c-}
      i2cdetect -y -r "$b" 2>/dev/null | grep -qE "^30:.* 36 " || continue
      hi=$(i2cget -y "$b" 0x36 0x0c 2>/dev/null) || continue
      i2cget -y "$b" 0x36 0x0b >/dev/null 2>&1 || continue
      [ $(( hi & 0xf0 )) -eq 0 ] && found="$found $b"
    done
    echo $found
  ' | tr -d '\r')
fi

BUSES=$(echo $BUSES)  # collapse whitespace
if [[ -z "$BUSES" ]]; then
  echo "No AS5600 encoders found on any board i2c bus." >&2
  exit 1
fi

NUM=$(echo "$BUSES" | wc -w)
echo "Found $NUM encoder(s) on bus(es): $BUSES" >&2

# Report magnet health once up front -- AGC near mid-scale means a good airgap,
# and MD/ML/MH tell you whether the magnet is seen / too weak / too strong.
adb shell '
  for b in '"$BUSES"'; do
    st=$(i2cget -y $b 0x36 0x0b 2>/dev/null); agc=$(i2cget -y $b 0x36 0x1a 2>/dev/null)
    if [ -z "$st" ]; then
      echo "  bus $b: NOT RESPONDING at 0x36 (no device on this channel)"
      continue
    fi
    s=$(( st )); md=$(( (s>>5)&1 )); ml=$(( (s>>4)&1 )); mh=$(( (s>>3)&1 ))
    health="OK"
    if [ $md -eq 0 ]; then
      health="NO MAGNET DETECTED"
      [ $ml -eq 1 ] && health="$health; FIELD TOO WEAK"
      [ $mh -eq 1 ] && health="$health; FIELD TOO STRONG"
    elif [ $ml -eq 1 ]; then
      health="MAGNET TOO WEAK (too far)"
    elif [ $mh -eq 1 ]; then
      health="MAGNET TOO STRONG (too close)"
    fi
    echo "  bus $b: status=$st agc=$agc  -> $health"
  done
' >&2

[[ "$MODE" == scan ]] && exit 0

# ---- poll ------------------------------------------------------------------
if [[ "$MODE" == once ]]; then
  ITER=1; SLEEP_US=0
else
  ITER=0  # 0 = forever
  SLEEP_US=$(( 1000000 / RATE ))
fi

if [[ $CSV -eq 1 ]]; then
  echo "host_unix_s,bus,raw,deg,mag,agc,status,magnet_ok"
else
  if [[ "$MODE" == stream ]]; then
    printf "%s\n" "Streaming at ${RATE}Hz (Ctrl-C to stop)." >&2
    printf "%s\n" "raw 0-4095 = 360deg | mag = field magnitude (12-bit) | agc = gain (LOW=strong field/close magnet)" >&2
    printf "%s\n" "flag: ! no magnet, w too weak/far, s too strong/close" >&2
  fi
  hdr="        time "
  for b in $BUSES; do hdr="$hdr|  bus$b    deg    mag  agc "; done
  echo "$hdr" >&2
fi

# The remote loop emits one record per encoder per sample as "bus raw status".
# The host adds its own wall-clock timestamp -- the board's RTC is unset (reads
# 2021), so board time is useless for correlating against camera/IMU logs.
#
# adb runs into a FIFO rather than a plain pipe so we hold its PID: if this
# script is killed (Ctrl-C, timeout) an un-reaped adb client keeps the stdout
# pipe open and anything downstream hangs forever. The trap kills it; the
# board-side loop then dies on its own from the broken write.
FIFO_DIR=$(mktemp -d)
FIFO="$FIFO_DIR/enc"
mkfifo "$FIFO"
ADB_PID=""

# Live streaming redraws one line in place (\r + erase-to-EOL) instead of
# scrolling. Only when stdout is a terminal: redirected to a file or a pipe,
# carriage returns would smear every sample onto one unreadable line, so those
# fall back to one line per sample. --once and --csv always use plain lines.
INPLACE=0
[[ $CSV -eq 0 && "$MODE" == stream && -t 1 ]] && INPLACE=1

cleanup() {
  trap - EXIT INT TERM
  [[ $INPLACE -eq 1 ]] && printf '\n'  # release the in-place line before exiting
  [[ -n "$ADB_PID" ]] && kill "$ADB_PID" 2>/dev/null
  rm -rf "$FIFO_DIR"
}
trap cleanup EXIT INT TERM

adb shell '
  iter='"$ITER"'; n=0
  while [ $iter -eq 0 ] || [ $n -lt $iter ]; do
    line=""
    for b in '"$BUSES"'; do
      # Word reads for the 12-bit pairs (RAW_ANGLE 0x0c/0x0d, MAGNITUDE
      # 0x1b/0x1c): one i2cget instead of two. Each i2cget is a process spawn
      # on busybox and the spawn, not the i2c transaction, is what caps the
      # sample rate -- so this is 4 spawns/encoder/sample rather than 6.
      # i2cget word mode returns the low byte FIRST, i.e. reg[n] is the low
      # byte and reg[n+1] the high byte, hence the un-obvious recombination.
      w=$(i2cget -y $b 0x36 0x0c w 2>/dev/null)
      st=$(i2cget -y $b 0x36 0x0b 2>/dev/null)
      m=$(i2cget -y $b 0x36 0x1b w 2>/dev/null)
      g=$(i2cget -y $b 0x36 0x1a 2>/dev/null)
      if [ -z "$w" ] || [ -z "$st" ]; then
        line="$line $b -1 0x00 -1 -1"
      else
        raw=$(( ((w & 0x0f) << 8) | ((w >> 8) & 0xff) ))
        mag=-1; [ -n "$m" ] && mag=$(( ((m & 0x0f) << 8) | ((m >> 8) & 0xff) ))
        agc=-1; [ -n "$g" ] && agc=$(( g ))
        line="$line $b $raw $st $mag $agc"
      fi
    done
    echo "$line"
    n=$(( n + 1 ))
    [ '"$SLEEP_US"' -gt 0 ] && usleep '"$SLEEP_US"'
  done
' > "$FIFO" 2>/dev/null &
ADB_PID=$!

# Strip adb's CR inline rather than piping through `tr`: tr block-buffers when
# its stdout is a pipe, so at ~200 B/s of samples the rows would sit unflushed
# in a 4KB buffer for tens of seconds instead of streaming live.
while read -r rec; do
  rec=${rec//$'\r'/}
  [[ -z "$rec" ]] && continue
  now=$(date +%s.%2N)
  out=$(printf "%12s " "$now")
  # shellcheck disable=SC2086
  set -- $rec
  while [[ $# -ge 5 ]]; do
    bus=$1; raw=$2; st=$3; mag=$4; agc=$5; shift 5
    if [[ "$raw" == "-1" ]]; then
      if [[ $CSV -eq 1 ]]; then echo "$now,$bus,,,,,,0"; else out="$out|   READ FAIL            "; fi
      continue
    fi
    deg10=$(( raw * 3600 / 4096 ))
    deg="$(( deg10 / 10 )).$(( deg10 % 10 ))"
    s=$((st)); md=$(( (s >> 5) & 1 )); ml=$(( (s >> 4) & 1 )); mh=$(( (s >> 3) & 1 ))
    if [[ $CSV -eq 1 ]]; then
      echo "$now,$bus,$raw,$deg,$mag,$agc,$st,$md"
    else
      # Field-strength flag: ! = no magnet, w = too weak/far, s = too strong/close.
      flag=" "
      [[ $mh -eq 1 ]] && flag="s"
      [[ $ml -eq 1 ]] && flag="w"
      [[ $md -eq 0 ]] && flag="!"
      out="$out|$(printf "%6s %7s %6s %4s%s" "$raw" "$deg" "$mag" "$agc" "$flag")"
    fi
  done
  if [[ $CSV -eq 0 ]]; then
    if [[ $INPLACE -eq 1 ]]; then
      printf '\r%s\033[K' "$out"
    else
      echo "$out"
    fi
  fi
done < "$FIFO"
wait "$ADB_PID" 2>/dev/null
cleanup
