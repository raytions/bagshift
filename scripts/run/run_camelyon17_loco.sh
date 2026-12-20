#!/usr/bin/env bash
# CAMELYON17 leave-one-center-out audit under the frozen CAMELYON16 protocol:
# folds -> UNI2-h features -> reference/matched Attention-MIL (5 seeds x 5 held-out centers)
# -> paired 128-patch selector evaluation (dispersed/localized/stratified/k-center, 10 draws)
# on the held-out center. Every stage is resumable.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
DATA="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/training"
BASE="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift"
SEEDS=(3407 2027 17 101 911)
GPUS=(${GPUS:-0 1 2 3})
OUT=artifacts/results/camelyon17_loco
mkdir -p "$OUT" "$BASE" artifacts/logs
grep -q "ALL DONE" "$DATA/extract.log" && [[ $(ls "$DATA"/center_*/*.tif | wc -l) == 500 ]] || { echo "CAMELYON17 unzip not finished" >&2; exit 1; }
[[ -f "$BASE/splits/all.csv" ]] || "$PY" -m bagshift.camelyon.prepare --camelyon17 --data-root "$DATA" --output-dir "$BASE/splits"

# Extraction (skipped slide by slide when the .h5 already exists, e.g. after a multi-machine split).
GPUS="${GPUS[*]}" scripts/run/extract_camelyon17_features.sh
[[ $(ls "$BASE"/features/*.h5 | grep -vc '\.tmp\.h5$') == 500 ]] || { echo "feature extraction incomplete" >&2; exit 1; }

i=0
for c in 0 1 2 3 4; do for arm in reference matched; do for seed in "${SEEDS[@]}"; do
  [[ -f "artifacts/checkpoints/camelyon17_loco${c}_${arm}_s${seed}/best.pt" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" -m bagshift.camelyon.train \
    --config "configs/camelyon17/camelyon17_loco${c}_${arm}.yaml" --seed "$seed" --output-suffix "_s${seed}" \
    > "artifacts/logs/camelyon17_loco${c}_${arm}_s${seed}.stdout.log" 2>&1 &
  i=$((i + 1)); while (( $(jobs -rp | wc -l) >= 2 * ${#GPUS[@]} )); do wait -n; done
done; done; done
wait

i=0
for c in 0 1 2 3 4; do for arm in reference matched; do
  [[ -f "$OUT/camelyon16_c17_center${c}_${arm}_s911_coverage_records.json" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" scripts/eval/run_coverage_selector_eval.py \
    --dataset camelyon16 --eval-config "configs/camelyon17/camelyon17_loco${c}_eval.yaml" \
    --checkpoint-template "artifacts/checkpoints/camelyon17_loco${c}_${arm}_s{seed}/best.pt" \
    --seeds "${SEEDS[@]}" --tag "c17_center${c}_${arm}" --output-dir "$OUT" > "$OUT/coverage_center${c}_${arm}.log" 2>&1 &
  i=$((i + 1)); while (( $(jobs -rp | wc -l) >= 2 * ${#GPUS[@]} )); do wait -n; done
done; done
wait
echo "ALL DONE"
