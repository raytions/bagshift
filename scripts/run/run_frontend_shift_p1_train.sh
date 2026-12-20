#!/usr/bin/env bash
# Front-end pilot P1 (docs/47): Attention-MIL trained on bags capped to 512/128 patches.
# C16: 5 seeds; C17: 5 LOCO folds x 5 seeds (3 before docs/47 addendum A2). Resumable (skips existing best.pt).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
GPUS=(${GPUS:-0 1 2 3})
mkdir -p artifacts/logs
jobs_list=()
for cap in 512 128; do
  for seed in 3407 2027 17 101 911; do jobs_list+=("camelyon16_cap${cap} frontend_c16_cap${cap} $seed"); done
  for c in 0 1 2 3 4; do for seed in 3407 2027 17 101 911; do
    jobs_list+=("camelyon17_loco${c}_cap${cap} frontend_c17_loco${c}_cap${cap} $seed")
  done; done
done
i=0
for job in "${jobs_list[@]}"; do
  read -r cfg out seed <<<"$job"
  [[ -f "artifacts/checkpoints/${out}_s${seed}/best.pt" && -f "artifacts/logs/${out}_s${seed}/runtime.json" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" -m bagshift.camelyon.train \
    --config "configs/frontend_shift/${cfg}.yaml" --seed "$seed" --output-suffix "_s${seed}" \
    > "artifacts/logs/${out}_s${seed}.stdout.log" 2>&1 &
  i=$((i + 1)); while (( $(jobs -rp | wc -l) >= 2 * ${#GPUS[@]} )); do wait -n; done
done
wait
echo "P1 TRAIN DONE"
