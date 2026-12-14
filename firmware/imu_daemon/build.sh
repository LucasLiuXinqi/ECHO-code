#!/usr/bin/env bash
# Cross-compile imu_daemon as a static armv7l binary for the sensor board.
# Static on purpose: the board's busybox userland offers no libc guarantee.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/build"
mkdir -p "${OUT_DIR}"
CC="${CC:-arm-linux-gnueabihf-gcc}"
"${CC}" -O2 -Wall -Wextra -static -o "${OUT_DIR}/imu_daemon" "${SCRIPT_DIR}/imu_daemon.c"
echo "Built ${OUT_DIR}/imu_daemon"
file "${OUT_DIR}/imu_daemon"
sha256sum "${OUT_DIR}/imu_daemon"
