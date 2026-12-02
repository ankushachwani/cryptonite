#!/usr/bin/env bash
# Two cores on the board: CPU on one core, CPU on two cores, accelerator + CPU. Run on the host the ESP32 is plugged into (from any directory), holds the board lock.
# SKIP_FLASH=1 reuses the firmware already on the board. Extra arguments go to host/run_hybrid.py.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${ESP32_LOCK:-/tmp/esp32.lock}"; exec 9>>"$LOCK"
PIO="${PIO:-$(command -v pio || echo "$HOME/.platformio/penv/bin/pio")}"; PORT="${ESP32_PORT:-/dev/ttyUSB0}"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && "$PIO" run -t upload --upload-port "$PORT") 2>&1 | tail -3; fi
python3 benchmark/host/run_hybrid.py "$@" 2>&1 | tee -a logs/run_hybrid.log
echo "=== ALL DONE ==="
