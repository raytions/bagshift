#!/usr/bin/env bash
# Union-before-MIL (K-window) on PANDA: cross-architecture (CLAM-SB/DSMIL/TransMIL,
# reference- and views-trained, 3 seeds) plus BagShift-v2 Attention seeds 101/911
# to bring the original 3-seed K-window run to 5 seeds. Same script, draws and Ks
# as artifacts/results/panda/k_ensemble_v2_s*.json.
# Usage: GPUS="2 3" scripts/eval/run_union_before_mil.sh [xarch|attention]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
OUT=artifacts/results/union_before_mil
mkdir -p "$OUT" artifacts/logs/bagshift
read -r -a GPUS <<< "${GPUS:-2 3}"

eval_config() { [[ "$1" == 3407 ]] && echo configs/panda/panda_eval.yaml || echo "configs/panda/panda_eval_s$1.yaml"; }
suffix() { [[ "$1" == 3407 ]] && echo "" || echo "_s$1"; }

jobs_list=()
if [[ "${1:-xarch}" == xarch ]]; then
  for arch in clam dsmil transmil; do
    for variant in "" _views; do
      for seed in 3407 2027 17; do
        jobs_list+=("panda_${arch}${variant}$(suffix "$seed") $seed ${arch}${variant}_s${seed}")
      done
    done
  done
else
  for seed in 101 911; do
    jobs_list+=("panda_v2_s${seed} $seed attention_v2_s${seed}")
  done
fi

run_worker() {
  local worker="$1" gpu="$2" i=0
  for job in "${jobs_list[@]}"; do
    if (( i++ % ${#GPUS[@]} != worker )); then continue; fi
    read -r ckpt seed name <<< "$job"
    out="$OUT/k_window_${name}.json"
    [[ -f "$out" ]] && continue
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 .venv312/bin/python scripts/eval/evaluate_k_window_ensemble.py \
      --task panda --config "$(eval_config "$seed")" --checkpoint "artifacts/checkpoints/$ckpt/best.pt" \
      --output "$out" > "artifacts/logs/bagshift/k_window_${name}.log" 2>&1
  done
}

for w in "${!GPUS[@]}"; do run_worker "$w" "${GPUS[$w]}" & done
wait
