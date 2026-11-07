#!/usr/bin/env bash
# Long-filter versions of all ten models on the board. Run on the Pi (after use_variant.sh raw); holds the board lock.
# SKIP_FLASH=1 reuses the firmware already on the board. Extra args go to run_rawtc.py (e.g. --resume).
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && ~/.platformio/penv/bin/pio run -t upload --upload-port /dev/ttyUSB0) 2>&1 | tail -5; fi
python3 benchmark/host/run_rawtc.py --models all "$@" 2>&1 | tee -a logs/run_rawtc.log
echo "=== ALL DONE ==="
