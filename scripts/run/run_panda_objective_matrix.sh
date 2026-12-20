#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CUDA_VISIBLE_DEVICES:=6}"
export CUDA_VISIBLE_DEVICES

if (( $# == 0 )); then
  seeds=(3407)
else
  seeds=("$@")
fi
variants=(full random spatial matched kl worst)
max_parallel="${MAX_PARALLEL:-4}"

run_one() {
  local variant="$1"
  local seed="$2"
  local log="artifacts/logs/panda_objective_matrix_${variant}_s${seed}.stdout.log"
  mkdir -p artifacts/logs
  .venv312/bin/python -m bagshift.panda.train_v2 \
    --config "configs/panda/panda_objective_${variant}.yaml" \
    --seed "$seed" \
    --output-suffix "_s${seed}" >"$log" 2>&1
}

for seed in "${seeds[@]}"; do
  for variant in "${variants[@]}"; do
    checkpoint="artifacts/checkpoints/panda_objective_${variant}_s${seed}/best.pt"
    runtime="artifacts/logs/panda_objective_${variant}_s${seed}/runtime.json"
    if [[ -f "$checkpoint" && -f "$runtime" ]]; then
      continue
    fi
    run_one "$variant" "$seed" &
    while (( $(jobs -rp | wc -l) >= max_parallel )); do
      wait -n
    done
  done
done
wait
