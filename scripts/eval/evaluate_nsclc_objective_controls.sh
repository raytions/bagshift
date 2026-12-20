#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:=6}"
export CUDA_VISIBLE_DEVICES

seeds=(3407 2027 17 101 911)
variants=(matched matched_heavy minimax)
mkdir -p artifacts/results/nsclc/objective_matrix

for seed in "${seeds[@]}"; do
  for variant in "${variants[@]}"; do
    checkpoint="artifacts/checkpoints/nsclc_objective_${variant}_s${seed}/best.pt"
    runtime="artifacts/logs/nsclc_objective_${variant}_s${seed}/runtime.json"
    if [[ ! -f "$checkpoint" || ! -f "$runtime" ]]; then
      continue
    fi
    .venv312/bin/python -m bagshift.nsclc.evaluate \
      --config configs/nsclc/nsclc_eval_strong.yaml \
      --checkpoint "$checkpoint" \
      --output "artifacts/results/nsclc/objective_matrix/${variant}_s${seed}.json" \
      --records \
      --seed "$seed"
  done
done
