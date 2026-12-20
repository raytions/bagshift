#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

seeds=(3407 2027 17 101 911)
draws=(0 1 2 3 4 5 6 7 8 9)
alphas=(025 050 100 150 200)
gpus_raw="${ALPHA_VALIDATION_GPUS:-1,2,3,4,5,6}"
IFS=',' read -r -a gpus <<<"$gpus_raw"
max_parallel="${MAX_PARALLEL:-${#gpus[@]}}"
job_index=0
mkdir -p artifacts/results/panda/alpha_validation

checkpoint_for() {
  local alpha="$1"
  local seed="$2"
  case "$alpha" in
    025) echo "artifacts/checkpoints/panda_objective_alpha025_s${seed}/best.pt" ;;
    050) echo "artifacts/checkpoints/panda_objective_matched_s${seed}/best.pt" ;;
    100) echo "artifacts/checkpoints/panda_objective_matched_heavy_s${seed}/best.pt" ;;
    150) echo "artifacts/checkpoints/panda_objective_alpha150_s${seed}/best.pt" ;;
    200) echo "artifacts/checkpoints/panda_objective_alpha200_s${seed}/best.pt" ;;
    *) return 1 ;;
  esac
}

run_one() {
  local alpha="$1"
  local seed="$2"
  local draw="$3"
  local gpu="$4"
  local checkpoint
  checkpoint="$(checkpoint_for "$alpha" "$seed")"
  local output="artifacts/results/panda/alpha_validation/alpha${alpha}_s${seed}_d${draw}.json"
  CUDA_VISIBLE_DEVICES="$gpu" .venv312/bin/python -m bagshift.panda.evaluate \
    --config configs/panda/panda_eval_validation.yaml \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --records \
    --seed "$seed" \
    --policy-draw "$draw" >/dev/null
}

for seed in "${seeds[@]}"; do
  for alpha in "${alphas[@]}"; do
    for draw in "${draws[@]}"; do
      output="artifacts/results/panda/alpha_validation/alpha${alpha}_s${seed}_d${draw}.json"
      if [[ -f "$output" ]]; then
        continue
      fi
      gpu="${gpus[$((job_index % ${#gpus[@]}))]}"
      run_one "$alpha" "$seed" "$draw" "$gpu" &
      job_index=$((job_index + 1))
      while (( $(jobs -rp | wc -l) >= max_parallel )); do
        wait -n
      done
    done
  done
done
wait
