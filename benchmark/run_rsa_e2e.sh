#!/usr/bin/env bash
# End-to-end RSA inference on the board (run on the Pi, repo root): flash the firmware, then latency + clips. Holds the shared board lock.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
(cd benchmark/firmware && ~/.platformio/penv/bin/pio run -t upload --upload-port /dev/ttyUSB0) 2>&1 | tail -5
python3 benchmark/host/run_rsa_e2e.py "$@" 2>&1 | tee logs/run_rsa_e2e.log
echo "=== ALL DONE ==="
