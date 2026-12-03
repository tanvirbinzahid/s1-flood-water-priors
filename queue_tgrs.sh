#!/bin/bash
# TGRS-review round (pre-registered in PROGRESS.md 2026-11-22 19:30). One GPU job at a time, low priority, GPU duty from
# gpu_duty.txt, every job under run_watch.py (15-min silence -> kill + retry). Resumable: finished runs are skipped.
#  A  eval_maperr.py: map-error sensitivity / false veto / pre-mask suppression on the 7 saved event-only models
#  B2 evwcshift (translated map), B4 evrandm (water-fraction-matched wrong map), B3 evpm (pre-event-derived mask): 5 seeds
#  B1 fixed-step label budget: 212 and 1000 labels at 4000 steps x batch 16, eval every 500 (= full-data recipe), ev and evwc, 5 seeds; full data seeds 3-4
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_HOME="./.torch_cache" HF_HUB_OFFLINE=1
PY=".venv/Scripts/python.exe -u -W ignore"
W() { local lg=$1; shift; $PY run_watch.py --log "$lg" --stall 900 --retries 2 -- "$@"; }
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p logs_tgrs results_ks_tgrs results_ks_budget
log "A: map-error evaluation"
W logs_tgrs/maperr.log $PY eval_maperr.py; log "maperr rc=$? $(tail -1 logs_tgrs/maperr.log | cut -c1-150)"
for inp in evwcshift evrandm evpm; do
  for s in 0 1 2 3 4; do
    [ -f results_ks_tgrs/ks_moco_${inp}_n212_s$s.json ] && { log "skip $inp s$s"; continue; }
    W logs_tgrs/${inp}_s$s.log $PY flood_ks.py --inp $inp --init moco --seed $s --out results_ks_tgrs
    log "$inp s$s rc=$? $(tail -1 logs_tgrs/${inp}_s$s.log | cut -c1-170)"
  done
done
for n in 212 1000; do
  for inp in ev evwc; do
    for s in 0 1 2 3 4; do
      [ -f results_ks_budget/ks_moco_${inp}_n${n}_s$s.json ] && { log "skip budget $inp n$n s$s"; continue; }
      W logs_tgrs/budget_${inp}_n${n}_s$s.log $PY flood_ks.py --inp $inp --init moco --n $n --steps 4000 --batch 16 --eval_every 500 --seed $s --out results_ks_budget
      log "budget $inp n$n s$s rc=$? $(tail -1 logs_tgrs/budget_${inp}_n${n}_s$s.log | cut -c1-170)"
    done
  done
done
for inp in ev evwc; do
  for s in 3 4; do
    [ -f results_ks_full/ks_moco_${inp}_nall_s$s.json ] && { log "skip full $inp s$s"; continue; }
    W logs_tgrs/full_${inp}_s$s.log $PY flood_ks.py --inp $inp --init moco --seed $s --n 0 --batch 16 --steps 4000 --eval_every 500 --out results_ks_full
    log "full $inp s$s rc=$? $(tail -1 logs_tgrs/full_${inp}_s$s.log | cut -c1-170)"
  done
done
log TGRS_DONE
