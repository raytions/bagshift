#!/usr/bin/env bash
# Plan C (P0-c): Attention-MIL trained with per-epoch dynamic 512-patch random resampling
# and full-bag validation (matching Slideflow / STAMP default).
# C16: 5 seeds; C17: 5 LOCO folds x 5 seeds = 30 runs. Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export BAGSHIFT_FEATURE_MIRROR="${BAGSHIFT_FEATURE_MIRROR:-/dev/shm/bagshift_frontend}"
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
GPUS=(${GPUS:-1 2 3 0})
MAX_JOBS="${MAX_JOBS:-6}"
mkdir -p artifacts/logs
jobs_list=()
for seed in 2027 17 101 911 3407; do
  jobs_list+=("camelyon16_cap512_dyn frontend_c16_cap512_dyn $seed")
done
for c in 0 1 2 3 4; do
  for seed in 3407 2027 17 101 911; do
    jobs_list+=("camelyon17_loco${c}_cap512_dyn frontend_c17_loco${c}_cap512_dyn $seed")
  done
done
i=0
for job in "${jobs_list[@]}"; do
  read -r cfg out seed <<<"$job"
  [[ -f "artifacts/checkpoints/${out}_s${seed}/best.pt" && -f "artifacts/logs/${out}_s${seed}/runtime.json" ]] && continue
  # Skip if another process is actively writing this log
  if pgrep -f "configs/frontend_shift/${cfg}.yaml --seed ${seed}" >/dev/null 2>&1; then
    continue
  fi
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" -m bagshift.camelyon.train \
    --config "configs/frontend_shift/${cfg}.yaml" --seed "$seed" --output-suffix "_s${seed}" \
    > "artifacts/logs/${out}_s${seed}.stdout.log" 2>&1 &
  i=$((i + 1))
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n; done
done
wait
echo "P0-c DYNAMIC 512 TRAIN DONE"
