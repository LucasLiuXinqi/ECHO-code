#!/usr/bin/env bash
# Deploy and (re)start the board IMU daemon. Thin wrapper over
# firmware/board_daemons.sh, which gives this and the encoder daemon one lifecycle:
# /data/imu_daemon, /etc/init.d/S99z_echo_daemons, /data/echo_daemons.conf.
#
# Usage: start_imu_daemon.sh [PORT [daemon args...]]
#   With no arguments the board config's port and arguments are used (installed
#   default: 9002 --burst 32 --rate-hz 50 --nice 10 --status-s 60). Arguments given
#   here replace them in the board config, so the next boot uses them too.
# The init script refuses to start while the vendor config still names lsm6dsv.
set -euo pipefail
M="$(cd "$(dirname "$0")/.." && pwd)/board_daemons.sh"
[[ -n "$(adb shell '[ -x /etc/init.d/S99z_echo_daemons ] && echo yes' | tr -d '\r')" ]] || "$M" install
"$M" deploy imu_daemon
if [[ $# -gt 0 ]]; then "$M" set imu_daemon "$@" >/dev/null; fi
"$M" restart imu_daemon
