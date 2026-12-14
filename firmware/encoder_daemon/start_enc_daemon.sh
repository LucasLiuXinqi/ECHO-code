#!/usr/bin/env bash
# Deploy and (re)start the board encoder daemon. Thin wrapper over
# firmware/board_daemons.sh, which gives this and the IMU daemon one lifecycle:
# /data/enc_daemon, /etc/init.d/S99z_echo_daemons, /data/echo_daemons.conf.
#
# Usage: start_enc_daemon.sh [BUS] [PORT]   (defaults: bus 10, port 9001)
#
# This starts the daemon now and records BUS/PORT in the board config. It does not
# make it start at boot; for that: firmware/board_daemons.sh enable enc_daemon
set -euo pipefail
BUS="${1:-10}"
PORT="${2:-9001}"
M="$(cd "$(dirname "$0")/.." && pwd)/board_daemons.sh"
[[ -n "$(adb shell '[ -x /etc/init.d/S99z_echo_daemons ] && echo yes' | tr -d '\r')" ]] || "$M" install
"$M" deploy enc_daemon
"$M" set enc_daemon "$PORT" --bus "$BUS" >/dev/null
"$M" restart enc_daemon
