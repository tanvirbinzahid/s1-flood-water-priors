#!/bin/bash
# Illustration models for the qualitative figure (v10): seed-0 WorldCover-channel and raw pre-event U-Nets with saved
# checkpoints (the published runs did not save weights). Results go to results_ks_viz/ so the published JSONs are untouched.
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_HOME="./.torch_cache" HF_HUB_OFFLINE=1
PY=".venv/Scripts/python.exe -u -W ignore"
W() { local lg=$1; shift; $PY run_watch.py --log "$lg" --stall 900 --retries 2 -- "$@"; }
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p logs_tgrs results_ks_viz
for inp in evwc evpre; do
  W logs_tgrs/viz_$inp.log $PY flood_ks.py --inp $inp --init moco --seed 0 --save_ckpt --out results_ks_viz
  log "$inp rc=$? $(tail -1 logs_tgrs/viz_$inp.log | cut -c1-170)"
done
log VIZ_DONE
