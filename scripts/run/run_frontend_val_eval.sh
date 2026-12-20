#!/usr/bin/env bash
# Plan C (P0-b): Score validation splits for train-full, static cap512/128, and dynamic cap512_dyn
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
OUT="artifacts/results/frontend_shift_c/p0b_val_records"
mkdir -p "$OUT"

C16_VAL="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/val.csv"
C17_BASE="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift/splits"
SHM="/dev/shm/bagshift_frontend"

ARMS=("${@:-full cap512 cap128}")
jobs_list=()
for arm in ${ARMS[@]}; do
  if [[ $arm == full ]]; then
    ck16="artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt"
    p0="--include-p0"
  else
    ck16="artifacts/checkpoints/frontend_c16_${arm}_s{seed}/best.pt"
    p0=""
  fi
  jobs_list+=("c16_train${arm} $C16_VAL $SHM $ck16 $arm -1 $p0")
  for c in 0 1 2 3 4; do
    if [[ $arm == full ]]; then
      ck17="artifacts/checkpoints/camelyon17_loco${c}_reference_s{seed}/best.pt"
    else
      ck17="artifacts/checkpoints/frontend_c17_loco${c}_${arm}_s{seed}/best.pt"
    fi
    jobs_list+=("c17_center${c}_train${arm} $C17_BASE/loco_center${c}/val.csv $SHM $ck17 $arm $c $p0")
  done
done

GPUS=(0 1 2 3)
i=0
for job in "${jobs_list[@]}"; do
  read -r tag csv feat ck arm cid p0 <<<"$job"
  [[ -f "$OUT/$tag.csv" ]] && continue
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % 4))]}" "$PY" scripts/eval/evaluate_frontend_val.py \
    --val-csv "$csv" --feature-dir "$feat" --checkpoint-pattern "$ck" \
    --train-arm "$arm" --center-id "$cid" $p0 --output "$OUT/$tag.csv" > "$OUT/$tag.log" 2>&1 &
  i=$((i + 1))
  while (( $(jobs -rp | wc -l) >= 4 )); do wait -n; done
done
wait
echo "P0-b VAL EVAL DONE (${ARMS[*]})"
