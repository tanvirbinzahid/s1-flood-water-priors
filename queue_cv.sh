#!/bin/bash
# Phase C (pre-registered in PROGRESS.md 2026-11-24 00:00): event-grouped 5-fold cross-validation over all 43 Kuro Siwo
# events (cache_ks/test_GRD/cv_folds.json from ks_cv_folds.py), MoCo R50 U-Net, 212 labels, 2400 steps (n212 recipe),
# arms ev (+ WorldCover suppression scored on the same model), evwc, evpre, evprem; seeds 0-2. Seed-outer order so
# partial results are balanced. Waits for queue_tgrs.sh to finish. Same watchdog / low priority / GPU duty as before.
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_HOME="./.torch_cache" HF_HUB_OFFLINE=1
PY=".venv/Scripts/python.exe -u -W ignore"
W() { local lg=$1; shift; $PY run_watch.py --log "$lg" --stall 900 --retries 2 -- "$@"; }
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
while ! grep -q TGRS_DONE queue_tgrs.log 2>/dev/null; do sleep 120; done
mkdir -p logs_cv results_ks_cv
for s in 0 1 2; do
  for f in 0 1 2 3 4; do
    for inp in ev evwc evpre evprem; do
      [ -f results_ks_cv/ks_moco_${inp}_n212_s${s}_cv$f.json ] && { log "skip $inp f$f s$s"; continue; }
      W logs_cv/${inp}_f${f}_s$s.log $PY flood_ks.py --inp $inp --init moco --seed $s --fold $f --out results_ks_cv
      log "$inp f$f s$s rc=$? $(tail -1 logs_cv/${inp}_f${f}_s$s.log | cut -c1-170)"
    done
  done
done
log CV_DONE
