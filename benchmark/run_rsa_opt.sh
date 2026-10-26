#!/usr/bin/env bash
# RSA optimisation study on the board (run on the Pi, repo root): flash, then every switch combination on all ten models. Holds the shared board lock.
# Resumable: RESUME=1 continues an interrupted run; SKIP_FLASH=1 reuses the firmware already on the board.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
if [ -z "${SKIP_FLASH:-}" ]; then (cd benchmark/firmware && ~/.platformio/penv/bin/pio run -t upload --upload-port /dev/ttyUSB0) 2>&1 | tail -3; fi
R=""; [ -n "${RESUME:-}" ] && R="--resume"
python3 benchmark/host/run_rsa_opt.py $R "$@" 2>&1 | tee -a logs/run_rsa_opt.log
echo "=== ALL DONE ==="
