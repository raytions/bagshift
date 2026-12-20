#!/usr/bin/env bash
# Confirmatory rerun pre-registered in docs/45: new seeds, frozen alpha=1, existing configs.
# Trains + evaluates PANDA (full, matched_heavy, worst) and CAMELYON16 (reference, matched). Resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SEEDS=(6101 6202 6303 6404 6505)
GPUS=(${GPUS:-0 1 2 3})
OUT=artifacts/results/confirmatory_frozen_alpha
mkdir -p "$OUT/panda" "$OUT/camelyon16" artifacts/logs

panda() {  # variant seed
  local ckpt="artifacts/checkpoints/panda_objective_$1_s$2/best.pt" out="$OUT/panda/$1_s$2.json"
  [[ -f "$ckpt" ]] || "$PY" -m bagshift.panda.train_v2 --config "configs/panda/panda_objective_$1.yaml" \
    --seed "$2" --output-suffix "_s$2" > "artifacts/logs/confirm_panda_$1_s$2.stdout.log" 2>&1
  [[ -f "$out" ]] || "$PY" -m bagshift.panda.evaluate --config configs/panda/panda_eval_strong.yaml \
    --checkpoint "$ckpt" --output "$out" --records --seed "$2"
}

camelyon() {  # config arm seed
  local ckpt="artifacts/checkpoints/camelyon16_$2_s$3/best.pt"
  [[ -f "$ckpt" ]] || "$PY" -m bagshift.camelyon.train --config "configs/camelyon16/$1.yaml" \
    --seed "$3" --output-suffix "_s$3" > "artifacts/logs/confirm_$1_s$3.stdout.log" 2>&1
  for draw in {0..9}; do
    local out="$OUT/camelyon16/$2_s$3_draw${draw}.json"
    [[ -f "$out" ]] || "$PY" -m bagshift.camelyon.evaluate --config configs/camelyon16/camelyon16_eval.yaml \
      --checkpoint "$ckpt" --seed "$3" --policy-draw "$draw" --output "$out"
  done
}

jobs_list=()
for seed in "${SEEDS[@]}"; do
  for v in full matched_heavy worst; do jobs_list+=("panda $v $seed"); done
  jobs_list+=("camelyon camelyon16_base reference $seed" "camelyon camelyon16_matched matched $seed")
done
i=0
for job in "${jobs_list[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" $job >> artifacts/logs/confirm_frozen_alpha.log 2>&1 &
  i=$((i + 1))
  while (( $(jobs -rp | wc -l) >= ${#GPUS[@]} )); do wait -n; done
done
wait
echo "ALL DONE" >> artifacts/logs/confirm_frozen_alpha.log
