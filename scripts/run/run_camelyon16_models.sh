#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SEEDS=(3407 2027 17 101 911)
CONFIGS=(camelyon16_base camelyon16_matched)
GPUS=(${CAMELYON_GPUS:-3 5})
mkdir -p artifacts/logs

jobs=()
index=0
for config in "${CONFIGS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    arm="${config#camelyon16_}"
    [[ "$arm" == base ]] && arm=reference
    checkpoint="artifacts/checkpoints/camelyon16_${arm}_s${seed}/best.pt"
    if [[ -f "$checkpoint" ]]; then
      echo "skip completed $checkpoint"
      continue
    fi
    gpu="${GPUS[$((index % ${#GPUS[@]}))]}"
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m bagshift.camelyon.train \
      --config "configs/camelyon16/${config}.yaml" --seed "$seed" --output-suffix "_s${seed}" \
      > "artifacts/logs/${config}_s${seed}.stdout.log" 2>&1 &
    jobs+=("$!")
    index=$((index + 1))
    if (( ${#jobs[@]} >= ${#GPUS[@]} )); then
      wait "${jobs[0]}"
      jobs=("${jobs[@]:1}")
    fi
  done
done
for job in "${jobs[@]}"; do wait "$job"; done
