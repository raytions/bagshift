#!/usr/bin/env bash
# UNI2-h features for CAMELYON17 (all 500 slides). Resumable; existing .h5 files are skipped.
# Split across machines by giving each a disjoint SHARDS list of the same NUM_SHARDS, e.g.
#   node:  NUM_SHARDS=16 SHARDS="0 1 2 3" GPUS="0 1 2 3"
#   node: NUM_SHARDS=16 SHARDS="$(seq -s ' ' 4 15)" GPUS="1 2 3 4 7"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
DATA="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/training"
BASE="${BAGSHIFT_DATA_ROOT:-./data}/CAMELYON17/features_bagshift"
GPUS=(${GPUS:-0 1 2 3})
NUM_SHARDS=${NUM_SHARDS:-$(( ${#GPUS[@]} * 2 ))}
SHARDS=(${SHARDS:-$(seq 0 $((NUM_SHARDS - 1)))})
i=0
for shard in "${SHARDS[@]}"; do
  tag="n${NUM_SHARDS}_shard${shard}"
  CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" "$PY" -m bagshift.camelyon.extract_features \
    --csv "$BASE/splits/all.csv" --output-dir "$BASE/features" --checkpoint ../../models/UNI2/pytorch_model.bin \
    --annotation-zip "$DATA/lesion_annotations.zip" --batch-size 64 --cpu-threads 4 --patch-size 256 \
    --target-mpp 0.5 --minimum-tissue 0.5 --shard-index "$shard" --num-shards "$NUM_SHARDS" \
    --log "$BASE/extract_${tag}.jsonl" > "$BASE/extract_${tag}.$(hostname).stdout.log" 2>&1 &
  i=$((i + 1))
done
wait
