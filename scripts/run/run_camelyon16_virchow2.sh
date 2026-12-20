#!/usr/bin/env bash
# Virchow2 second-encoder replication on CAMELYON16: reference-only and matched Attention-MIL
# (5 seeds), then paired 128-patch evaluation of dispersed/localized/stratified/k-center (10 draws).
# The UNI2-h matched checkpoints are also run through the same selector evaluation for comparison.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SEEDS=(3407 2027 17 101 911)
GPUS=(${GPUS:-0 1 2 3})
OUT=artifacts/results/camelyon16_virchow2
FEATURES="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_virchow2/features"
n=$(ls "$FEATURES"/*.h5 2>/dev/null | grep -vc '\.tmp\.h5$' || true)
(( n == 399 )) || { echo "only $n/399 Virchow2 feature files" >&2; exit 1; }
mkdir -p "$OUT" artifacts/logs

train() {  # config arm seed
  [[ -f "artifacts/checkpoints/camelyon16_$2_s$3/best.pt" ]] || "$PY" -m bagshift.camelyon.train \
    --config "configs/camelyon16/$1.yaml" --seed "$3" --output-suffix "_s$3" > "artifacts/logs/$1_s$3.stdout.log" 2>&1
}
i=0
for seed in "${SEEDS[@]}"; do
  for arm in reference matched; do
    config=camelyon16_virchow2_$arm; [[ $arm == reference ]] && config=camelyon16_virchow2_base
    CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" train "$config" "virchow2_$arm" "$seed" &
    i=$((i + 1)); while (( $(jobs -rp | wc -l) >= ${#GPUS[@]} )); do wait -n; done
  done
done
wait

coverage() {  # tag eval_config checkpoint_template
  "$PY" scripts/eval/run_coverage_selector_eval.py --dataset camelyon16 --eval-config "$2" \
    --checkpoint-template "$3" --seeds "${SEEDS[@]}" --tag "$1" --output-dir "$OUT" > "$OUT/coverage_$1.log" 2>&1
}
CUDA_VISIBLE_DEVICES=${GPUS[0]} coverage virchow2_reference configs/camelyon16/camelyon16_virchow2_eval.yaml \
  'artifacts/checkpoints/camelyon16_virchow2_reference_s{seed}/best.pt' &
CUDA_VISIBLE_DEVICES=${GPUS[1]} coverage virchow2_matched configs/camelyon16/camelyon16_virchow2_eval.yaml \
  'artifacts/checkpoints/camelyon16_virchow2_matched_s{seed}/best.pt' &
CUDA_VISIBLE_DEVICES=${GPUS[2]} coverage uni2_matched configs/camelyon16/camelyon16_eval.yaml \
  'artifacts/checkpoints/camelyon16_matched_s{seed}/best.pt' &
wait
