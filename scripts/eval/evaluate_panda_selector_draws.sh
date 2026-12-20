#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:=6}"
export CUDA_VISIBLE_DEVICES

model_seeds=(3407 2027 17 101 911)
variants=(full random spatial matched matched_heavy alpha200 minimax)
draws=(0 1 2 3 4 5 6 7 8 9)
max_parallel="${MAX_PARALLEL:-4}"
mkdir -p artifacts/results/panda/objective_selector_draws

run_one() {
  local model_seed="$1"
  local variant="$2"
  local draw="$3"
  local checkpoint="artifacts/checkpoints/panda_objective_${variant}_s${model_seed}/best.pt"
  local output="artifacts/results/panda/objective_selector_draws/${variant}_s${model_seed}_d${draw}.json"
  .venv312/bin/python -m bagshift.panda.evaluate \
    --config configs/panda/panda_eval_stressors.yaml \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --records \
    --seed "$model_seed" \
    --policy-draw "$draw" >/dev/null
}

for model_seed in "${model_seeds[@]}"; do
  for variant in "${variants[@]}"; do
    checkpoint="artifacts/checkpoints/panda_objective_${variant}_s${model_seed}/best.pt"
    runtime="artifacts/logs/panda_objective_${variant}_s${model_seed}/runtime.json"
    if [[ ! -f "$checkpoint" || ! -f "$runtime" ]]; then
      continue
    fi
    for draw in "${draws[@]}"; do
      output="artifacts/results/panda/objective_selector_draws/${variant}_s${model_seed}_d${draw}.json"
      if [[ -f "$output" ]]; then
        continue
      fi
      run_one "$model_seed" "$variant" "$draw" &
      while (( $(jobs -rp | wc -l) >= max_parallel )); do
        wait -n
      done
    done
  done
done
wait
