#!/usr/bin/env bash
# Long 1-D filters: CPU on one and two cores vs the accelerator. Run on the Pi, holds the board lock.
# SKIP_FLASH=1 reuses the firmware already on the board.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && ~/.platformio/penv/bin/pio run -t upload --upload-port /dev/ttyUSB0) 2>&1 | tail -3; fi
python3 benchmark/host/run_fir.py 2>&1 | tee -a logs/run_fir.log
echo "=== ALL DONE ==="
