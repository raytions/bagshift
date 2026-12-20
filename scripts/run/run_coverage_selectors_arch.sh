#!/usr/bin/env bash
# Coverage-aware selectors x MIL architecture (gated attention, CLAM-SB, DSMIL, TransMIL).
#  train: CLAM-SB/DSMIL/TransMIL reference-only on CAMELYON16 and CAMELYON17 LOCO (5 centers), 5 seeds,
#         ABMIL protocol (configs/camelyon1{6,7}/*_{clam,dsmil,transmil}.yaml, bagshift.train_strong).
#  eval:  run_coverage_selector_eval.py --topk (dispersed/localized/stratified/kcenter x 10 draws, topk, topk_self)
#         on PANDA + NSCLC (existing 3-seed checkpoints) and CAMELYON16/17 (5 seeds).
# Job queue shared by several machines through mkdir locks on shared storage; every job is skipped once its
# output exists, so rerunning the same command resumes. One worker per entry of SLOTS (GPU ids, repeat
# an id for two jobs on one GPU). A lock left by a dead worker of the same host is removed automatically.
# Usage: SLOTS="0 0 1 1" nohup scripts/run/run_coverage_selectors_arch.sh > log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY="${PYTHON_BIN:-$PWD/.venv312/bin/python}"
R3="${BAGSHIFT_ARTIFACT_ROOT:-artifacts/coverage_selectors_arch}"
REC="$R3/records" LOCKS="$R3/locks" FAILED="$R3/failed" JOBLOG="$R3/logs/jobs"
mkdir -p "$REC" "$LOCKS" "$FAILED" "$JOBLOG"
read -r -a SLOTS <<< "${SLOTS:-0}"
HOST=$(hostname)
SEEDS5=(3407 2027 17 101 911)
SEEDS3=(3407 2027 17)
CK=artifacts/checkpoints

# job line: name|done-file|dependency-file (or -)|command
jobs_list() {
  local a s c sfx
  for s in "${SEEDS3[@]}"; do
    [[ $s == 3407 ]] && sfx="" || sfx="_s$s"
    for a in attention clam dsmil transmil; do
      ck="$CK/panda_$a$sfx/best.pt"
      echo "eval_panda_${a}_s$s|$REC/panda_${a}_s${s}_coverage_records.json|$ck|$PY scripts/eval/run_coverage_selector_eval.py --dataset panda --topk --seeds $s --tag $a --workers 4 --output-dir $REC --checkpoint-template $ck"
      ck="$CK/nsclc_${a}_ref512$sfx/best.pt"
      echo "eval_nsclc_${a}_s$s|$REC/nsclc_${a}_s${s}_coverage_records.json|$ck|$PY scripts/eval/run_coverage_selector_eval.py --dataset nsclc --topk --seeds $s --tag $a --workers 4 --output-dir $REC --checkpoint-template $ck"
    done
  done
  for s in "${SEEDS5[@]}"; do for a in clam dsmil transmil; do
    for c in c16 0 1 2 3 4; do
      if [[ $c == c16 ]]; then n=camelyon16_$a; cfg=configs/camelyon16/camelyon16_$a.yaml
      else n=camelyon17_loco${c}_$a; cfg=configs/camelyon17/camelyon17_loco${c}_$a.yaml; fi
      echo "train_${n}_s$s|$R3/logs/${n}_s$s/runtime.json|-|$PY -m bagshift.train_strong --config $cfg --seed $s --output-suffix _s$s"
    done
  done; done
  for s in "${SEEDS5[@]}"; do for a in attention clam dsmil transmil; do
    for c in c16 0 1 2 3 4; do
      if [[ $c == c16 ]]; then ref="$CK/camelyon16_reference_s$s/best.pt"; tag=$a; n=camelyon16_$a; ev=configs/camelyon16/camelyon16_eval.yaml
      else ref="$CK/camelyon17_loco${c}_reference_s$s/best.pt"; tag=c17_center${c}_$a; n=camelyon17_loco${c}_$a; ev=configs/camelyon17/camelyon17_loco${c}_eval.yaml; fi
      if [[ $a == attention ]]; then ck=$ref; dep=$ref; else ck="$R3/checkpoints/${n}_s$s/best.pt"; dep="$R3/logs/${n}_s$s/runtime.json"; fi
      echo "eval_camelyon16_${tag}_s$s|$REC/camelyon16_${tag}_s${s}_coverage_records.json|$dep|$PY scripts/eval/run_coverage_selector_eval.py --dataset camelyon16 --eval-config $ev --topk --seeds $s --tag $tag --workers 4 --output-dir $REC --checkpoint-template $ck --reference-template $ref"
    done
  done; done
}

claim() {  # mkdir is atomic on NFS; a lock of a dead local worker is stale
  local lock="$LOCKS/$1"
  if mkdir "$lock" 2>/dev/null; then echo "$HOST $BASHPID" > "$lock/owner"; return 0; fi
  read -r h p < "$lock/owner" 2>/dev/null || return 1
  if [[ $h == "$HOST" ]] && ! kill -0 "$p" 2>/dev/null; then rm -rf "$lock"; claim "$1"; return; fi
  return 1
}

worker() {
  local gpu="$1" progress name done dep cmd
  while :; do
    progress=0 pending=0
    while IFS='|' read -r name done dep cmd; do
      [[ -f $done ]] && continue
      (( $(ls "$FAILED/$name".* 2>/dev/null | wc -l) >= 2 )) && continue
      pending=1
      [[ $dep != - && ! -f $dep ]] && continue
      claim "$name" || continue
      [[ -f $done ]] && { rm -rf "$LOCKS/$name"; continue; }
      echo "$(date +%F_%T) $HOST gpu$gpu start $name"
      if CUDA_VISIBLE_DEVICES="$gpu" $cmd < /dev/null >> "$JOBLOG/$name.log" 2>&1 && [[ -f $done ]]; then
        echo "$(date +%F_%T) $HOST gpu$gpu done $name"
      else
        touch "$FAILED/$name.$HOST.$BASHPID.$(date +%s)"; echo "$(date +%F_%T) $HOST gpu$gpu FAILED $name"
      fi
      rm -rf "$LOCKS/$name"; progress=1
    done < <(jobs_list)
    (( pending )) || break
    (( progress )) || sleep 120  # waiting for dependencies or jobs held by other workers
  done
  echo "$(date +%F_%T) $HOST gpu$gpu worker finished"
}

for gpu in "${SLOTS[@]}"; do worker "$gpu" & sleep 2; done
wait
