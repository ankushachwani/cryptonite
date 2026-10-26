#!/usr/bin/env bash
# Full on-board benchmark (run on the Pi, repo root): CPU baseline + accuracy, then the RSA study. Holds the shared board lock.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK="${LOCK:-/usr/local/share/esp32.lock}"; exec 9>>"$LOCK"
flock -n 9 || { echo "board busy, waiting..."; flock 9; }
mkdir -p results/raw logs
python3 benchmark/host/run_cpu.py --n_clips 240 --naive_clips 12 --budget_s 20 2>&1 | tee logs/run_cpu.log
python3 benchmark/host/run_rsa.py --api-too 2>&1 | tee logs/run_rsa.log
echo "=== ALL DONE ==="
