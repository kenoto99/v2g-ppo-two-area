#!/bin/bash
cd "$(dirname "$0")/.."
set -x
nice python3 scripts/vehicle_level.py
nice python3 scripts/robustness.py
nice python3 scripts/raw_clip_breakdown.py
echo POST2-DONE
