#!/usr/bin/env bash
# Puts one set of models (int8, w4a8, raw or raw_eq) into firmware/models, ready to build and flash.
set -euo pipefail
cd "$(dirname "$0")"
V="${1:?usage: use_variant.sh int8|w4a8|raw|raw_eq}"; D="export/variants/$V"
[ -d "$D" ] || { echo "no such variant: $V"; exit 1; }
cp "$D"/*.bin firmware/models/
echo "firmware/models now holds the $V models"
