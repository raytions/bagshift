#!/usr/bin/env bash
# Re-encode the exact CAMELYON16 UNI2-h patches (coords, tissue/tumour fractions copied) with Virchow2.
# Output under ${BAGSHIFT_DATA_ROOT}. Resumable: existing .h5 files are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SRC=${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift
OUT=${OUT:-${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_virchow2}
GPUS=(${CAMELYON_GPUS:-0 1 2 3})
mkdir -p "$OUT"
{ head -1 "$SRC/splits/train.csv"; for s in train val test; do tail -n +2 "$SRC/splits/$s.csv"; done; } > "$OUT/all_slides.csv"
for shard in "${!GPUS[@]}"; do
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" "$PYTHON_BIN" -m bagshift.camelyon.extract_features \
    --csv "$OUT/all_slides.csv" --output-dir "$OUT/features" --encoder virchow2 \
    --checkpoint ../../models/Virchow2/model/model.safetensors --annotation-zip /dev/null \
    --coords-from "$SRC/features" --batch-size 128 --cpu-threads 4 \
    --shard-index "$shard" --num-shards "${#GPUS[@]}" --log "$OUT/extract_shard${shard}.jsonl" \
    > "$OUT/extract_shard${shard}.stdout.log" 2>&1 &
done
wait
