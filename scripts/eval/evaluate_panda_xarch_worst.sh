#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
SEEDS=(${SEEDS:-3407 2027 17 101 911})
GPUS=(${GPUS:-0 2 3 4 5})

mkdir -p artifacts/results/panda/xarch_objective artifacts/logs/xarch_objective_eval

variants=(clam_matched clam_worst dsmil_matched dsmil_worst transmil_matched transmil_worst)
declare -A roots=(
  [clam_matched]=panda_clam_views
  [clam_worst]=panda_clam_worst
  [dsmil_matched]=panda_dsmil_views
  [dsmil_worst]=panda_dsmil_worst
  [transmil_matched]=panda_transmil_views
  [transmil_worst]=panda_transmil_worst
)

pids=()
i=0
for seed in "${SEEDS[@]}"; do
  for variant in "${variants[@]}"; do
    gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
    checkpoint="artifacts/checkpoints/${roots[$variant]}_xarch_s${seed}/best.pt"
    output="artifacts/results/panda/xarch_objective/${variant}_s${seed}.json"
    log="artifacts/logs/xarch_objective_eval/${variant}_s${seed}.stdout.log"
    [[ -f "${checkpoint}" ]] || { echo "missing checkpoint: ${checkpoint}" >&2; exit 1; }
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -m bagshift.panda.evaluate \
      --config configs/panda/panda_eval_strong.yaml \
      --checkpoint "${checkpoint}" --output "${output}" --records --seed "${seed}" \
      >"${log}" 2>&1 &
    pids+=("$!")
    ((i+=1))
    if (( ${#pids[@]} == ${#GPUS[@]} )); then
      for pid in "${pids[@]}"; do wait "${pid}"; done
      pids=()
    fi
  done
done
for pid in "${pids[@]}"; do wait "${pid}"; done

echo "All cross-architecture objective evaluations completed."
