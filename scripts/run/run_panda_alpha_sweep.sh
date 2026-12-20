#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

seeds=(3407 2027 17 101 911)
variants=(alpha025 alpha150 alpha200)
gpus_raw="${ALPHA_GPUS:-1,2,3,4,5,6}"
IFS=',' read -r -a gpus <<<"$gpus_raw"
max_parallel="${MAX_PARALLEL:-${#gpus[@]}}"
job_index=0

run_one() {
  local variant="$1"
  local seed="$2"
  local gpu="$3"
  local log="artifacts/logs/panda_alpha_sweep_${variant}_s${seed}.stdout.log"
  mkdir -p artifacts/logs
  CUDA_VISIBLE_DEVICES="$gpu" .venv312/bin/python -m bagshift.panda.train_v2 \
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
    gpu="${gpus[$((job_index % ${#gpus[@]}))]}"
    run_one "$variant" "$seed" "$gpu" &
    job_index=$((job_index + 1))
    while (( $(jobs -rp | wc -l) >= max_parallel )); do
      wait -n
    done
  done
done
wait
