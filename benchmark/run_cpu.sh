#!/usr/bin/env bash
# CPU baseline and accuracy on the board. Run on the host the ESP32 is plugged into, holds the board lock.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${ESP32_LOCK:-/tmp/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
python3 benchmark/host/run_cpu.py --n_clips 240 --naive_clips 12 --budget_s 20 2>&1 | tee logs/run_cpu.log
echo "=== ALL DONE ==="
