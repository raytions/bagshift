#!/usr/bin/env bash
# Paired 128-patch selector evaluation (dispersed/localized/stratified/kcenter) of
# reference-only, matched-average, MHIM-MIL and MIL-Dropout arms, 5 seeds.
# Usage: GPUS="0 1" scripts/eval/run_strong_baseline_eval.sh [arm ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
ARMS=("${@:-reference matched mhim midropout}")
read -r -a ARMS <<< "${ARMS[*]}"
OUT=artifacts/results/strong_baselines
mkdir -p "$OUT/logs"
template() {  # dataset arm
  case "$1:$2" in
    panda:reference) echo "artifacts/checkpoints/panda_objective_full_s{seed}/best.pt" ;;
    panda:*) echo "artifacts/checkpoints/panda_objective_$2_s{seed}/best.pt" ;;
    camelyon16:*) echo "artifacts/checkpoints/camelyon16_$2_s{seed}/best.pt" ;;
  esac
}
jobs_list=()
for arm in "${ARMS[@]}"; do
  for dataset in panda camelyon16; do
    for seed in 3407 2027 17 101 911; do jobs_list+=("$dataset $arm $seed"); done
  done
done
run_worker() {
  local worker="$1" gpu="$2" i=0
  for job in "${jobs_list[@]}"; do
    if (( i++ % ${#GPUS[@]} != worker )); then continue; fi
    read -r dataset arm seed <<< "$job"
    [[ -f "$OUT/${dataset}_${arm}_s${seed}_coverage_records.json" ]] && continue
    ckpt=$(template "$dataset" "$arm"); ckpt=${ckpt/\{seed\}/$seed}
    [[ -f "$ckpt" ]] || { echo "missing $ckpt"; continue; }
    CUDA_VISIBLE_DEVICES="$gpu" .venv312/bin/python scripts/eval/run_coverage_selector_eval.py \
      --dataset "$dataset" --seeds "$seed" --tag "$arm" --workers 4 --output-dir "$OUT" \
      --checkpoint-template "$(template "$dataset" "$arm")" >> "$OUT/logs/${dataset}_${arm}.log" 2>&1
  done
}
for w in "${!GPUS[@]}"; do run_worker "$w" "${GPUS[$w]}" & done
wait
