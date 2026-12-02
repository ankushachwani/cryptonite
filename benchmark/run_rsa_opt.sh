#!/usr/bin/env bash
# Measures each optimization on the board: flashes, then runs the 0,1,8,24 masks on all ten models. Run on the host the ESP32 is plugged into, holds the board lock.
# RESUME=1 continues an interrupted run. SKIP_FLASH=1 reuses the firmware already on the board. Extra arguments go to host/run_rsa_opt.py.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${ESP32_LOCK:-/tmp/esp32.lock}"; exec 9>>"$LOCK"
PIO="${PIO:-$(command -v pio || echo "$HOME/.platformio/penv/bin/pio")}"; PORT="${ESP32_PORT:-/dev/ttyUSB0}"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && "$PIO" run -t upload --upload-port "$PORT") 2>&1 | tail -3; fi
R=""; [ -n "${RESUME:-}" ] && R="--resume"
python3 benchmark/host/run_rsa_opt.py $R "$@" 2>&1 | tee -a logs/run_rsa_opt.log
echo "=== ALL DONE ==="
