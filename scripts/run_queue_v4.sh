#!/bin/bash
# Training queue of the v4 study (two workers). Usage: bash scripts/run_queue_v4.sh <queue-file>
# Each line of the queue file: <tag> <seed> <steps> [extra args]   (extra args may contain JSON)
cd "$(dirname "$0")/.."
Q=${1:-scripts/queue_v4.txt}
NW=${NW:-2}
run_line() {
  local line="$1"
  local tag seed steps extra
  read -r tag seed steps extra <<< "$line"
  if [ -f "results/ppo_${tag}_s${seed}/meta.json" ]; then echo "skip $tag $seed"; return; fi
  if [[ "$extra" == --cfg* ]]; then
    local cfg="${extra#--cfg }"
    nice python3 scripts/train_ppo.py --tag "$tag" --seed "$seed" --steps "$steps" --cfg "$cfg" > "results/train_${tag}_s${seed}.log" 2>&1
  else
    nice python3 scripts/train_ppo.py --tag "$tag" --seed "$seed" --steps "$steps" $extra > "results/train_${tag}_s${seed}.log" 2>&1
  fi
  echo "done $tag $seed $(date +%H:%M)"
}
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$NW" ]; do sleep 5; done
  run_line "$line" &
done < "$Q"
wait
