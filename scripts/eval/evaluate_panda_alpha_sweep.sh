#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:=1}"
export CUDA_VISIBLE_DEVICES

seeds=(3407 2027 17 101 911)
variants=(alpha025 alpha150 alpha200)
mkdir -p artifacts/results/panda/alpha_sweep

for seed in "${seeds[@]}"; do
  for variant in "${variants[@]}"; do
    checkpoint="artifacts/checkpoints/panda_objective_${variant}_s${seed}/best.pt"
    output="artifacts/results/panda/alpha_sweep/${variant}_s${seed}.json"
    .venv312/bin/python -m bagshift.panda.evaluate \
      --config configs/panda/panda_eval_strong.yaml \
      --checkpoint "$checkpoint" \
      --output "$output" \
      --records \
      --seed "$seed"
  done
done
