#!/usr/bin/env bash
# Manage ECHO's board daemons (imu_daemon, enc_daemon) from the recording host over adb.
#
# One lifecycle for both: binaries at /data/<name>, one init script
# (/etc/init.d/S99z_echo_daemons, from firmware/board/) and one config
# (/data/echo_daemons.conf, lines "<name> <on|off> <port> [args...]").
# adb is used only for control; data flows over TCP (adb forward on this board).
#
#   board_daemons.sh install              push init script, push config if the board has none
#   board_daemons.sh install --force-conf also replace the board config (old one backed up)
#   board_daemons.sh uninstall            remove the init script (binaries and config stay)
#   board_daemons.sh deploy [NAME...]     push built binaries (default: every built one)
#   board_daemons.sh start|stop|restart|status [NAME]
#   board_daemons.sh enable|disable NAME  set "on"/"off" (start at boot or not)
#   board_daemons.sh set NAME PORT [ARGS...]  replace NAME's port and arguments, keeping on/off
#   board_daemons.sh config               print the board config
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INIT_LOCAL="$HERE/board/S99z_echo_daemons"
CONF_LOCAL="$HERE/board/echo_daemons.conf"
INIT_BOARD=/etc/init.d/S99z_echo_daemons
CONF_BOARD=/data/echo_daemons.conf
declare -A BUILT=([imu_daemon]="$HERE/imu_daemon/build/imu_daemon" [enc_daemon]="$HERE/encoder_daemon/build/enc_daemon")

board() { adb shell "$@" | tr -d '\r'; }
need_init() { [[ -n "$(board "[ -x $INIT_BOARD ] && echo yes")" ]] || { echo "init script not installed; run: $0 install" >&2; exit 1; }; }
known() { [[ -n "${BUILT[$1]:-}" ]] || { echo "unknown daemon '$1' (known: ${!BUILT[*]})" >&2; exit 2; }; }

cmd="${1:-}"; shift || true
case "$cmd" in
  install)
    adb push "$INIT_LOCAL" "$INIT_BOARD" >/dev/null && board "chmod 755 $INIT_BOARD"
    if [[ "${1:-}" == --force-conf ]] || [[ -z "$(board "[ -f $CONF_BOARD ] && echo yes")" ]]; then
      board "[ -f $CONF_BOARD ] && cp $CONF_BOARD $CONF_BOARD.bak-\$(date +%Y%m%dT%H%M%S); true"
      adb push "$CONF_LOCAL" "$CONF_BOARD" >/dev/null; echo "config pushed"
    else echo "board config kept (use --force-conf to replace)"; fi
    echo "installed $INIT_BOARD ($(md5sum "$INIT_LOCAL" | cut -c1-8))"; board "$INIT_BOARD status" ;;
  uninstall)
    board "rm -f $INIT_BOARD"; echo "removed $INIT_BOARD (daemons keep running until stopped or reboot)" ;;
  deploy)
    names=("$@"); [[ ${#names[@]} -gt 0 ]] || names=("${!BUILT[@]}")
    for n in "${names[@]}"; do known "$n"; b="${BUILT[$n]}"
      if [[ ! -f "$b" ]]; then echo "$n: not built ($b); skipped"; continue; fi
      adb push "$b" "/data/$n" >/dev/null && board "chmod 755 /data/$n"
      echo "$n: deployed $(sha256sum "$b" | cut -c1-16), board md5 $(board "md5sum /data/$n" | cut -c1-8)"
    done ;;
  start|stop|restart|status)
    need_init; [[ -z "${1:-}" ]] || known "$1"; board "$INIT_BOARD $cmd ${1:-}" ;;
  enable|disable)
    need_init; known "${1:?NAME}"; state=$([[ $cmd == enable ]] && echo on || echo off)
    board "sed -i -E 's/^([[:space:]]*$1[[:space:]]+)(on|off)([[:space:]])/\\1$state\\3/' $CONF_BOARD"
    board "grep -E '^[[:space:]]*$1[[:space:]]' $CONF_BOARD" ;;
  set)
    need_init; known "${1:?NAME}"; name=$1; port=${2:?PORT}; shift 2; args="$*"
    [[ "$port" =~ ^[0-9]+$ ]] || { echo "port must be a number" >&2; exit 2; }
    [[ "$args" != *[\'\"\|\;\&\$\`\\]* ]] || { echo "arguments may not contain quotes or shell syntax" >&2; exit 2; }
    state=$(board "grep -E '^[[:space:]]*$name[[:space:]]' $CONF_BOARD" | awk '{print $2}'); state=${state:-off}
    board "sed -i -E '/^[[:space:]]*$name[[:space:]]/d' $CONF_BOARD && echo '$name $state $port $args' >> $CONF_BOARD"
    board "grep -E '^[[:space:]]*$name[[:space:]]' $CONF_BOARD" ;;
  config)
    board "cat $CONF_BOARD" ;;
  *)
    sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
