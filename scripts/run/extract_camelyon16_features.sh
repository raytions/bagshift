#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
DATA_ROOT="${CAMELYON16_ROOT:?Set CAMELYON16_ROOT to the public dataset root}"
UNI2_CHECKPOINT="${UNI2_CHECKPOINT:?Set UNI2_CHECKPOINT to the UNI2-h checkpoint}"
GPUS=(${CAMELYON_GPUS:-3 5})
if (( ${#GPUS[@]} != 2 )); then
  echo "CAMELYON_GPUS must contain exactly two GPU indices" >&2
  exit 2
fi

common=(
  --output-dir ${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/features
  --checkpoint "$UNI2_CHECKPOINT"
  --batch-size 64 --cpu-threads 4 --patch-size 256 --target-mpp 0.5 --minimum-tissue 0.5
  --num-shards 2
)

extract() {
  local gpu="$1" split="$2" shard="$3" annotations="$4"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -m bagshift.camelyon.extract_features \
    --csv "${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/splits/${split}.csv" \
    --annotation-zip "$annotations" --shard-index "$shard" \
    --log "${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON/CAMELYON16_features_bagshift/extract_${split}_shard${shard}.jsonl" \
    "${common[@]}"
}

pids=()
for shard in 0 1; do
  gpu="${GPUS[$shard]}"
  extract "$gpu" train "$shard" "$DATA_ROOT/training/lesion_annotations.zip" &
  pids+=("$!")
  (
    extract "$gpu" val "$shard" "$DATA_ROOT/training/lesion_annotations.zip"
    extract "$gpu" test "$shard" "$DATA_ROOT/testing/lesion_annotations.zip"
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
