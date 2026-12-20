#!/usr/bin/env bash
# Plan C (P0-d): Same-budget mitigation evaluation (512 & 128: random, stratified, kcenter, topk + K1 boundary)
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
OUT="artifacts/results/frontend_shift_c/p0d_records"
mkdir -p "$OUT"

C16_CSV="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/test.csv"
C17_BASE="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift/splits"
SHM="/dev/shm/bagshift_frontend"
V2_FEAT="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_virchow2/features"

jobs_list=(
  "0 c16_uni2 $C16_CSV $SHM artifacts/checkpoints/camelyon16_reference_s{seed}/best.pt 1"
  "1 c16_virchow2 $C16_CSV $V2_FEAT artifacts/checkpoints/camelyon16_virchow2_reference_s{seed}/best.pt 0"
  "2 c17_center0 $C17_BASE/loco_center0/test.csv $SHM artifacts/checkpoints/camelyon17_loco0_reference_s{seed}/best.pt 0"
  "3 c17_center1 $C17_BASE/loco_center1/test.csv $SHM artifacts/checkpoints/camelyon17_loco1_reference_s{seed}/best.pt 0"
  "0 c17_center2 $C17_BASE/loco_center2/test.csv $SHM artifacts/checkpoints/camelyon17_loco2_reference_s{seed}/best.pt 0"
  "1 c17_center3 $C17_BASE/loco_center3/test.csv $SHM artifacts/checkpoints/camelyon17_loco3_reference_s{seed}/best.pt 0"
  "2 c17_center4 $C17_BASE/loco_center4/test.csv $SHM artifacts/checkpoints/camelyon17_loco4_reference_s{seed}/best.pt 0"
)

for job in "${jobs_list[@]}"; do
  read -r gpu tag csv feat ck timing <<<"$job"
  [[ -f "$OUT/$tag.csv" ]] && continue
  extra=()
  if [[ $timing == 1 ]]; then
    extra+=(--measure-timing --timing-output "$OUT/timing_${tag}.csv")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/eval/evaluate_frontend_mitigation.py \
    --test-csv "$csv" --feature-dir "$feat" --checkpoint-pattern "$ck" \
    --output "$OUT/$tag.csv" "${extra[@]}" > "$OUT/$tag.log" 2>&1 &
  while (( $(jobs -rp | wc -l) >= 4 )); do wait -n; done
done
wait
echo "P0-d MITIGATION EVAL DONE"
