#!/bin/bash
# Phase C2 (pre-registered in PROGRESS.md 2026-11-25 02:10): GEOID-Flood v1.0, flood_geoid.py (mirrors flood_ks.py),
# MoCo R50 U-Net, 212 labels, 2400 steps, seeds 0-2; arms ev (+WorldCover suppression, soft/oracle via --extra_sup),
# evwc, evpre, evprem, evrand. Scored on the test split (AoI-disjoint; shares events with train) and on the held-out set
# (9 events, temporally and event-disjoint). Waits for queue_cv.sh. GPU smoke test first; aborts if it fails.
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_HOME="./.torch_cache" HF_HUB_OFFLINE=1
PY=".venv/Scripts/python.exe -u -W ignore"
W() { local lg=$1; shift; $PY run_watch.py --log "$lg" --stall 1200 --retries 2 -- "$@"; }
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
while ! grep -q CV_DONE queue_cv.log 2>/dev/null; do sleep 120; done
mkdir -p logs_geoid results_geoid
if [ ! -f logs_geoid/smoke_ok ]; then
  for inp in ev evprem evrand; do
    W logs_geoid/smoke_$inp.log $PY flood_geoid.py --inp $inp --init moco --seed 0 --steps 40 --eval_every 40 --nval 64 --test_limit 300 --extra_sup --out ./tmp/geoid_smoke
    rc=$?; log "smoke $inp rc=$rc $(tail -1 logs_geoid/smoke_$inp.log | cut -c1-170)"
    [ $rc -ne 0 ] && { log "SMOKE FAILED - abort"; exit 1; }
  done
  rm -rf ./tmp/geoid_smoke; touch logs_geoid/smoke_ok
fi
for s in 0 1 2; do
  for inp in ev evwc evpre evprem evrand; do
    [ -f results_geoid/geoid_moco_${inp}_n212_s$s.json ] && { log "skip $inp s$s"; continue; }
    X=""; [ $inp = ev ] && X="--extra_sup"
    W logs_geoid/${inp}_s$s.log $PY flood_geoid.py --inp $inp --init moco --seed $s $X --out results_geoid
    log "$inp s$s rc=$? $(tail -1 logs_geoid/${inp}_s$s.log | cut -c1-170)"
  done
done
log GEOID_DONE
