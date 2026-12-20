#!/usr/bin/env bash
# Front-end pilot (docs/47) scoring. MODE=p0: mask/component variants on reference checkpoints.
# MODE=p1: full bag + inference caps for train-full (reference) and train-cap512/128 checkpoints.
# FEATURES may point to a local mirror (same file names). Resumable per output file.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
MODE=${MODE:-p0}
GPUS=(${GPUS:-0 1 2 3})
C16=${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift
C17="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift"
OUT=${OUT:-artifacts/results/frontend_shift_pilot/${MODE}_records}
mkdir -p "$OUT"
jobs_list=()
if [[ $MODE == p0 ]]; then
  jobs_list+=("c16 $C16/splits/test.csv ${C16_FEATURES:-$C16/features} artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt full 3407,2027,17,101,911")
  for c in 0 1 2 3 4; do
    jobs_list+=("c17_center$c $C17/splits/loco_center$c/test.csv ${C17_FEATURES:-$C17/features} artifacts/checkpoints/camelyon17_loco${c}_reference_s{seed}/best.pt full 3407,2027,17,101,911")
  done
else
  for arm in full cap512 cap128; do
    ck16=artifacts/checkpoints/frontend_c16_${arm}_s{seed}/best.pt; [[ $arm == full ]] && ck16=artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt
    jobs_list+=("c16_train$arm $C16/splits/test.csv ${C16_FEATURES:-$C16/features} $ck16 $arm 3407,2027,17,101,911")
    for c in 0 1 2 3 4; do
      ck17=artifacts/checkpoints/frontend_c17_loco${c}_${arm}_s{seed}/best.pt; [[ $arm == full ]] && ck17=artifacts/checkpoints/camelyon17_loco${c}_reference_s{seed}/best.pt
      jobs_list+=("c17_center${c}_train$arm $C17/splits/loco_center$c/test.csv ${C17_FEATURES:-$C17/features} $ck17 $arm 3407,2027,17,101,911")
    done
  done
fi
i=0
for job in "${jobs_list[@]}"; do
  read -r tag csv feat ck arm seeds <<<"$job"
  [[ -f "$OUT/$tag.csv" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" scripts/eval/evaluate_frontend_shift.py --mode "$MODE" \
    --test-csv "$csv" --feature-dir "$feat" --checkpoint-pattern "$ck" --train-arm "$arm" \
    ${VARIANTS:+--variants $VARIANTS} --seeds ${seeds//,/ } --output "$OUT/$tag.csv" > "$OUT/$tag.log" 2>&1 &
  i=$((i + 1)); while (( $(jobs -rp | wc -l) >= ${MAX_JOBS:-6} )); do wait -n; done
done
wait
echo "$MODE EVAL DONE"
