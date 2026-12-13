#!/bin/bash
# All post-training evaluations of the v4 study, in order. Usage: bash scripts/run_post_v4.sh
cd "$(dirname "$0")/.."
set -x
nice python3 scripts/evaluate_all.py PPO
nice python3 scripts/timing.py
nice python3 scripts/chained_days.py
nice python3 scripts/degradation_report.py
nice python3 scripts/vehicle_level.py
nice python3 scripts/robustness.py
nice python3 scripts/raw_clip_breakdown.py
echo POST-DONE
