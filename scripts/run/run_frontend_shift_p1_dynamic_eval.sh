#!/usr/bin/env bash
# Plan C (P0-c): Evaluate per-epoch dynamic 512-patch trained models on test & val splits,
# then compute unified single-draw summaries and updated validation threshold recalibration.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/scripts/analysis${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
OUT="artifacts/results/frontend_shift_c/p0c_test_records"
mkdir -p "$OUT"

C16_TEST="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
C17_BASE="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift/splits"
SHM="/dev/shm/bagshift_frontend"

jobs_list=(
  "c16_traincap512_dyn $C16_TEST $SHM artifacts/checkpoints/frontend_c16_cap512_dyn_s{seed}/best.pt"
)
for c in 0 1 2 3 4; do
  jobs_list+=("c17_center${c}_traincap512_dyn $C17_BASE/loco_center${c}/test.csv $SHM artifacts/checkpoints/frontend_c17_loco${c}_cap512_dyn_s{seed}/best.pt")
done

GPUS=(0 1 2 3)
i=0
for job in "${jobs_list[@]}"; do
  read -r tag csv feat ck <<<"$job"
  [[ -f "$OUT/$tag.csv" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % 4))]}" "$PY" scripts/eval/evaluate_frontend_shift.py \
    --mode p1 --test-csv "$csv" --feature-dir "$feat" --checkpoint-pattern "$ck" \
    --train-arm cap512_dyn --output "$OUT/$tag.csv" > "$OUT/$tag.log" 2>&1 &
  i=$((i + 1))
  while (( $(jobs -rp | wc -l) >= 4 )); do wait -n; done
done
wait

# Validation scoring for cap512_dyn
bash scripts/run/run_frontend_val_eval.sh cap512_dyn

# Unified summaries including cap512_dyn
for agg in single_draw seed_ensemble draw_seed_ensemble; do
  "$PY" scripts/analysis/summarize_frontend_shift_unified.py \
    --mode p1 --agg "$agg" \
    --record-dirs artifacts/results/frontend_shift_pilot/p1_records "$OUT" \
    --out-dir "artifacts/results/frontend_shift_c/p0c_dynamic_train/$agg"
done

# Updated P0-b threshold recalibration including M3 train512_dyn
"$PY" scripts/analysis/analyze_threshold_recalibration.py
echo "P0-c DYNAMIC 512 EVAL + SUMMARY + RECALIBRATION DONE"
