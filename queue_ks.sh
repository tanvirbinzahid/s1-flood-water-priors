#!/bin/bash
# Kuro Siwo main experiment: MoCo ResNet50 U-Net, 4 inputs x 7 seeds, 212 labels, official event split.
# Seed-major order so a partial run stays balanced across inputs. Finished runs are skipped (resumable).
# Launch through run_low.py (below-normal priority); GPU busy fraction comes from gpu_duty.txt (0.65).
cd "$(dirname "$0")" || exit 1
unset PYTHONPATH
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_HOME="./.torch_cache"
PY=".venv/Scripts/python.exe -u -W ignore"
log() { echo "[$(date +%H:%M:%S)] $*"; }
for s in 0 1 2 3 4 5 6; do
  for inp in ev evwc evpre evrand; do
    $PY flood_ks.py --inp $inp --init moco --seed $s > ks_${inp}_s$s.log 2>&1
    log "$inp s$s rc=$? $(tail -1 ks_${inp}_s$s.log | cut -c1-220)"
  done
done
log "KS_MAIN_DONE"
