#!/usr/bin/env bash
# Patho-Bench matched cap-2048 experiment (P0-2b):
# Train ABMIL with per-epoch dynamic 2048-patch resampling across:
#   - CAMELYON16 UNI2-h (5 seeds, val_loss tie-breaking matching c16_valloss_reference)
#   - CAMELYON16 Virchow2 (5 seeds, matching camelyon16_virchow2_reference)
#   - CAMELYON17 LOCO (5 folds x 5 seeds = 25 checkpoints, matching camelyon17_loco*_reference)
# Then evaluate both cap-2048 inference (10 draws/seed) and full-bag inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export BAGSHIFT_CACHE_MEMORY=1
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
GPUS=(${GPUS:-0 1 2 3})
MAX_JOBS="${MAX_JOBS:-4}"
OUT_DIR="artifacts/results/review3/pathobench_cap2048"
mkdir -p artifacts/logs "$OUT_DIR"

SEEDS=(3407 2027 17 101 911)

jobs_list=()
for seed in "${SEEDS[@]}"; do
  jobs_list+=("camelyon16_cap2048_dyn_valloss c16_valloss_cap2048_dyn $seed")
done
for seed in "${SEEDS[@]}"; do
  jobs_list+=("camelyon16_virchow2_cap2048_dyn frontend_c16_virchow2_cap2048_dyn $seed")
done
for c in 0 1 2 3 4; do
  for seed in "${SEEDS[@]}"; do
    jobs_list+=("camelyon17_loco${c}_cap2048_dyn frontend_c17_loco${c}_cap2048_dyn $seed")
  done
done

echo "[$(date +%H:%M:%S)] Launching ${#jobs_list[@]} cap-2048 training runs (MAX_JOBS=$MAX_JOBS)..."
i=0
for job in "${jobs_list[@]}"; do
  read -r cfg out seed <<<"$job"
  if [[ -f "artifacts/checkpoints/${out}_s${seed}/best.pt" && -f "artifacts/logs/${out}_s${seed}/runtime.json" ]]; then
    continue
  fi
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m bagshift.camelyon.train \
    --config "configs/frontend_shift/${cfg}.yaml" --seed "$seed" --output-suffix "_s${seed}" \
    > "artifacts/logs/${out}_s${seed}.stdout.log" 2>&1 &
  i=$((i + 1))
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
    wait -n
  done
done
wait
echo "[$(date +%H:%M:%S)] All 35 cap-2048 training runs complete."

echo "[$(date +%H:%M:%S)] Running cap-2048 + full-bag evaluation (10 draws/seed)..."
eval_jobs=()

if [[ ! -f "$OUT_DIR/p1_c16_uni2_train2048.csv" ]]; then
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" scripts/eval/evaluate_frontend_shift.py \
    --mode p1 --caps 2048 --draws 10 --train-arm cap2048_dyn \
    --test-csv ${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv \
    --feature-dir ${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/features \
    --checkpoint-pattern 'artifacts/checkpoints/c16_valloss_cap2048_dyn_s{seed}/best.pt' \
    --output "$OUT_DIR/p1_c16_uni2_train2048.csv" \
    > "$OUT_DIR/eval_c16_uni2.log" 2>&1 &
fi

if [[ ! -f "$OUT_DIR/p1_c16_virchow2_train2048.csv" ]]; then
  CUDA_VISIBLE_DEVICES="${GPUS[1]}" "$PY" scripts/eval/evaluate_frontend_shift.py \
    --mode p1 --caps 2048 --draws 10 --train-arm cap2048_dyn \
    --test-csv ${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv \
    --feature-dir "${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_virchow2/features" \
    --checkpoint-pattern 'artifacts/checkpoints/frontend_c16_virchow2_cap2048_dyn_s{seed}/best.pt' \
    --output "$OUT_DIR/p1_c16_virchow2_train2048.csv" \
    > "$OUT_DIR/eval_c16_virchow2.log" 2>&1 &
fi

for c in 0 1 2 3 4; do
  if [[ ! -f "$OUT_DIR/p1_c17_loco${c}_train2048.csv" ]]; then
    gpu="${GPUS[$(((c + 2) % ${#GPUS[@]}))]}"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/eval/evaluate_frontend_shift.py \
      --mode p1 --caps 2048 --draws 10 --train-arm cap2048_dyn \
      --test-csv "${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift/splits/loco_center${c}/test.csv" \
      --feature-dir ${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift/features \
      --checkpoint-pattern "artifacts/checkpoints/frontend_c17_loco${c}_cap2048_dyn_s{seed}/best.pt" \
      --output "$OUT_DIR/p1_c17_loco${c}_train2048.csv" \
      > "$OUT_DIR/eval_c17_loco${c}.log" 2>&1 &
    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
      wait -n
    done
  fi
done
wait

echo "[$(date +%H:%M:%S)] Running analysis script..."
"$PY" scripts/analysis/analyze_pathobench_cap2048.py
echo "[$(date +%H:%M:%S)] PATHOBENCH_CAP2048_DONE"
