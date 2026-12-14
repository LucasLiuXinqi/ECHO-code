#!/usr/bin/env bash
# Cross-compile enc_daemon as a static armv7l binary for the sensor board.
#
# Static on purpose: the board runs a minimal busybox userland with no
# guarantee of a matching libc, so a dynamically linked binary may not run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"

CC="${CC:-arm-linux-gnueabihf-gcc}"

"${CC}" -O2 -Wall -Wextra -static \
    -o "${OUT_DIR}/enc_daemon" \
    "${SCRIPT_DIR}/enc_daemon.c"

echo "Built ${OUT_DIR}/enc_daemon"
file "${OUT_DIR}/enc_daemon"
