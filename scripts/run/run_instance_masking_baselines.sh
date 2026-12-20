#!/usr/bin/env bash
# Train MHIM-MIL and MIL-Dropout baselines on PANDA and CAMELYON16 (5 seeds each).
# Usage: GPUS="0 1 2 3" PER_GPU=2 scripts/run/run_instance_masking_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
PER_GPU="${PER_GPU:-2}"
mkdir -p artifacts/logs/bagshift
jobs_list=()
for method in mhim midropout; do
  for seed in 3407 2027 17 101 911; do
    jobs_list+=("bagshift.panda.train_v2 configs/panda/panda_objective_${method}.yaml panda_objective_${method} $seed")
    jobs_list+=("bagshift.camelyon.train configs/camelyon16/camelyon16_${method}.yaml camelyon16_${method} $seed")
  done
done
slots=$(( ${#GPUS[@]} * PER_GPU ))
run_slot() {
  local slot="$1" gpu="${GPUS[$(( $1 % ${#GPUS[@]} ))]}" i=0
  for job in "${jobs_list[@]}"; do
    if (( i++ % slots != slot )); then continue; fi
    read -r module config name seed <<< "$job"
    [[ -f "artifacts/logs/${name}_s${seed}/runtime.json" ]] && continue
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 .venv312/bin/python -m "$module" --config "$config" \
      --seed "$seed" --output-suffix "_s${seed}" > "artifacts/logs/bagshift/train_${name}_s${seed}.log" 2>&1
  done
}
for (( s = 0; s < slots; s++ )); do run_slot "$s" & done
wait
