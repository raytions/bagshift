#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv312/bin/python}"

# Five-seed, architecture-matched comparison of matched-average and
# per-case worst-policy training. GPUs 1 and 6 are intentionally omitted.
GPUS=(${GPUS:-0 2 3 4 5})
SEEDS=(${SEEDS:-3407 2027 17 101 911})

mkdir -p artifacts/logs/xarch_objective

tasks=()
for seed in "${SEEDS[@]}"; do
  tasks+=("clam_matched|configs/panda/panda_clam_views.yaml|${seed}")
  tasks+=("clam_worst|configs/panda/panda_clam_worst.yaml|${seed}")
  tasks+=("dsmil_matched|configs/panda/panda_dsmil_views.yaml|${seed}")
  tasks+=("dsmil_worst|configs/panda/panda_dsmil_worst.yaml|${seed}")
  tasks+=("transmil_matched|configs/panda/panda_transmil_views.yaml|${seed}")
  tasks+=("transmil_worst|configs/panda/panda_transmil_worst.yaml|${seed}")
done

run_batch() {
  local -a pids=("$@")
  local status=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
  done
  return "${status}"
}

pids=()
launch_index=0
for i in "${!tasks[@]}"; do
  IFS='|' read -r variant config seed <<< "${tasks[$i]}"
  suffix="_xarch_s${seed}"
  log="artifacts/logs/xarch_objective/${variant}_s${seed}.stdout.log"
  case "${variant}" in
    clam_matched) root="panda_clam_views" ;;
    clam_worst) root="panda_clam_worst" ;;
    dsmil_matched) root="panda_dsmil_views" ;;
    dsmil_worst) root="panda_dsmil_worst" ;;
    transmil_matched) root="panda_transmil_views" ;;
    transmil_worst) root="panda_transmil_worst" ;;
  esac
  runtime="artifacts/logs/${root}${suffix}/runtime.json"
  if [[ -f "${runtime}" ]]; then
    echo "[skip completed] variant=${variant} seed=${seed}"
    continue
  fi
  gpu="${GPUS[$((launch_index % ${#GPUS[@]}))]}"
  ((launch_index+=1))
  echo "[launch] gpu=${gpu} variant=${variant} seed=${seed}"
  CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -m bagshift.train_strong \
    --config "${config}" --seed "${seed}" --output-suffix "${suffix}" \
    >"${log}" 2>&1 &
  pids+=("$!")
  if (( ${#pids[@]} == ${#GPUS[@]} )); then
    run_batch "${pids[@]}"
    pids=()
  fi
done

if (( ${#pids[@]} > 0 )); then
  run_batch "${pids[@]}"
fi

echo "All cross-architecture objective trainings completed."
