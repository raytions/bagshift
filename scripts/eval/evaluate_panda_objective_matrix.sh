#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:=6}"
export CUDA_VISIBLE_DEVICES

if (( $# == 0 )); then
  seeds=(3407 2027 17 101 911)
else
  seeds=("$@")
fi
variants=(full random spatial matched matched_heavy kl minimax worst)
mkdir -p artifacts/results/panda/objective_matrix

for seed in "${seeds[@]}"; do
  for variant in "${variants[@]}"; do
    checkpoint="artifacts/checkpoints/panda_objective_${variant}_s${seed}/best.pt"
    output="artifacts/results/panda/objective_matrix/${variant}_s${seed}.json"
    if [[ ! -f "$checkpoint" ]]; then
      echo "missing checkpoint: $checkpoint" >&2
      continue
    fi
    .venv312/bin/python -m bagshift.panda.evaluate \
      --config configs/panda/panda_eval_strong.yaml \
      --checkpoint "$checkpoint" \
      --output "$output" \
      --records \
      --seed "$seed"
  done
done
