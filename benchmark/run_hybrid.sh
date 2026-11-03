#!/usr/bin/env bash
# Two cores on the board: CPU on one core, CPU on two cores, accelerator + CPU. Run on the Pi from anywhere, holds the board lock.
# SKIP_FLASH=1 reuses the firmware already on the board. Extra arguments go to host/run_hybrid.py.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && ~/.platformio/penv/bin/pio run -t upload --upload-port /dev/ttyUSB0) 2>&1 | tail -3; fi
python3 benchmark/host/run_hybrid.py "$@" 2>&1 | tee -a logs/run_hybrid.log
echo "=== ALL DONE ==="
