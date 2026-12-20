#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SEEDS=(3407 2027 17 101 911)
ARMS=(reference matched)
GPUS=(${CAMELYON_GPUS:-3 5})
mkdir -p artifacts/results/camelyon16 artifacts/logs

run_worker() {
  local worker="$1" gpu="$2" task=0
  for arm in "${ARMS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if (( task % ${#GPUS[@]} == worker )); then
        checkpoint="artifacts/checkpoints/camelyon16_${arm}_s${seed}/best.pt"
        for draw in {0..9}; do
          OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
            CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m bagshift.camelyon.evaluate \
            --config configs/camelyon16/camelyon16_eval.yaml --checkpoint "$checkpoint" --seed "$seed" \
            --policy-draw "$draw" --output "artifacts/results/camelyon16/${arm}_s${seed}_draw${draw}.json"
        done
        if [[ "$arm" == matched ]]; then
          OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
            CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m bagshift.camelyon.k_window \
            --config configs/camelyon16/camelyon16_eval.yaml --checkpoint "$checkpoint" \
            --output "artifacts/results/camelyon16/k_window_s${seed}.json"
        fi
      fi
      task=$((task + 1))
    done
  done
}

pids=()
for worker in "${!GPUS[@]}"; do
  run_worker "$worker" "${GPUS[$worker]}" > "artifacts/logs/camelyon16_eval_worker${worker}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
