"""Phase A1-A3 (pre-registered 2026-11-22): map-error sensitivity and false-veto analysis of post-hoc suppression on the
7 saved Kuro Siwo event-only MoCo R50 models (models_ks/ks_moco_ev_n212_s{0..6}.pt), official 10 test events.
Variants of the veto mask (flood logit set to -inf where the mask is water):
  wc                 WorldCover water (class 80)                  - the published suppression
  shift{4,8,16,32,64} WorldCover rolled diagonally by k px (wrap-around; water fraction unchanged)
  erode{1,2,4} / dilate{1,2,4}   WorldCover eroded / dilated by k px (3x3 structuring element, k iterations)
  drop{10,25,50}     a seeded random k% of WorldCover water connected components removed
  premask            pre-event-derived mask (rule from ks_premask_rule.py, chosen on training events)
  oracle             true permanent-water label
Per event and variant: confusion counts (flood/perm/water/nw, [TP,FP,FN]) and veto diagnostics:
  tf  true flood pixels; tf_pred  true flood predicted flood by the model; tf_vetoed  of those, inside the veto mask;
  pf_vetoed  predicted-flood pixels inside the mask (all); mask_px  mask pixels.
Output: results_ks/maperr.json (per seed) + printed seed-mean summary."""
import json
import os
import time

import numpy as np
import torch
import segmentation_models_pytorch as smp
from scipy.ndimage import binary_dilation, binary_erosion, label, uniform_filter

ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_ks/test_GRD'; dev = 'cuda'
src = open(f'{ROOT}/flood_ks.py', encoding='utf8').read(); ns = {}
exec(src[src.index('TRAIN_ACTS'):src.index('ap = argparse')], ns); TEST = ns['TEST_ACTS']
M = json.load(open(f'{C}/meta.json')); N = M['N']; S = M['samples']
X = np.memmap(f'{C}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
Y = np.memmap(f'{C}/Y.i8', np.int8, 'r', shape=(N, 224, 224)); W = np.memmap(f'{C}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
ev = np.array([s['actid'] for s in S]); te = np.where(np.isin(ev, TEST))[0]
SH = json.load(open(f'{C}/pre_shift_q75.json')); RULE = json.load(open(f'{C}/pre_mask_rule.json'))
MEAN = torch.tensor([-12.59, -20.26], device=dev).view(1, 2, 1, 1); STD = torch.tensor([5.26, 5.91], device=dev).view(1, 2, 1, 1)
OUT = f'{ROOT}/results_ks/maperr.json'
st3 = np.ones((3, 3), bool)


def drop(w, frac, rng):
    o = w.copy()
    for i in range(len(w)):
        lb, n = label(w[i])
        if n:
            k = int(round(frac * n)); gone = rng.choice(np.arange(1, n + 1), k, replace=False) if k else []
            o[i][np.isin(lb, gone)] = False
    return o


def premask(x_pre, e):
    p = x_pre + np.array([SH[str(int(a))] for a in e], np.float32)[:, :, None, None]
    k = RULE['kernel']; p = p if k == 1 else uniform_filter(p, size=(1, 1, k, k), mode='nearest')
    vv, vh = p[:, 0] < RULE['vv_thr'], p[:, 1] < RULE['vh_thr']
    return {'VV': vv, 'VH': vh, 'both': vv & vh}[RULE['band']]


def masks(w, y, x_pre, e, rng):
    m = {'wc': w, 'premask': premask(x_pre, e), 'oracle': y == 1}
    for k in (4, 8, 16, 32, 64):
        m[f'shift{k}'] = np.roll(w, (k, k), axis=(1, 2))
    for k in (1, 2, 4):
        m[f'erode{k}'] = np.stack([binary_erosion(a, st3, iterations=k) for a in w])
        m[f'dilate{k}'] = np.stack([binary_dilation(a, st3, iterations=k) for a in w])
    for f in (10, 25, 50):
        m[f'drop{f}'] = drop(w, f / 100, rng)
    return m


def cnt(p, y):
    v = y >= 0; o = {}
    for nm, pp, tt in (('flood', p == 2, y == 2), ('perm', p == 1, y == 1), ('water', p >= 1, y >= 1), ('nw', p == 0, y == 0)):
        q = pp & v; t = tt & v; o[nm] = np.array([(q & t).sum(), (q & ~t).sum(), (~q & t).sum()], np.int64)
    return o


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for s in range(7):
    if str(s) in res:
        continue
    t0 = time.time(); model = smp.Unet('resnet50', encoder_weights=None, in_channels=2, classes=3)
    model.load_state_dict(torch.load(f'{ROOT}/models_ks/ks_moco_ev_n212_s{s}.pt', map_location='cpu', weights_only=True)); model = model.to(dev).eval()
    rng = np.random.RandomState(100 + s); per = {}; tb = time.time()
    for bi, i in enumerate(range(0, len(te), 32)):
        b = te[i:i + 32]; x = np.asarray(X[b], np.float32); y = np.asarray(Y[b]).astype(np.int64); y[y == 3] = -1
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            lo = model((torch.from_numpy(x[:, 0]).to(dev) - MEAN) / STD).float()
        pb = lo.argmax(1).cpu().numpy(); lo2 = lo.clone(); lo2[:, 2] = -1e9; pv = lo2.argmax(1).cpu().numpy()   # prediction if vetoed
        mk = masks(np.asarray(W[b]) == 80, y, x[:, 1], ev[b], rng)
        v = y >= 0; eb = ev[b]; tf = (y == 2) & v; tfp = tf & (pb == 2); pf = (pb == 2) & v
        for nm, m in [('base', None)] + list(mk.items()):
            p = pb if m is None else np.where(m, pv, pb)
            rows = {}
            for kk, pp, tt in (('flood', p == 2, y == 2), ('perm', p == 1, y == 1), ('water', p >= 1, y >= 1), ('nw', p == 0, y == 0)):
                q = pp & v; t = tt & v
                rows[kk] = np.stack([(q & t).sum((1, 2)), (q & ~t).sum((1, 2)), (~q & t).sum((1, 2))], 1)
            if m is not None:
                rows['diag'] = np.stack([tf.sum((1, 2)), tfp.sum((1, 2)), (tfp & m).sum((1, 2)), (pf & m).sum((1, 2)), (m & v).sum((1, 2))], 1)
            for e_ in np.unique(eb):
                sel = eb == e_; d = per.setdefault(str(int(e_)), {}).setdefault(nm, {})
                for kk, r in rows.items():
                    d[kk] = d.get(kk, 0) + r[sel].sum(0).astype(np.int64)
        if bi % 50 == 0:
            print('seed', s, 'batch', bi, f'{time.time() - tb:.0f}s', flush=True)
    res[str(s)] = {e: {nm: {kk: np.asarray(vv).tolist() for kk, vv in d.items()} for nm, d in vs.items()} for e, vs in per.items()}
    json.dump(res, open(OUT, 'w')); print('seed', s, f'{time.time() - t0:.0f}s', flush=True)
    del model; torch.cuda.empty_cache()

iou = lambda c: c[0] / max(sum(c), 1)
names = list(next(iter(res['0'].values())).keys())
print(f"{'variant':10s} {'flood':>7s} {'d_flood':>8s} {'water':>7s} {'tf_vetoed%':>10s}")
for nm in names:
    fl, wa, fv = [], [], []
    for s in res:
        tot = {kk: np.sum([res[s][e][nm][kk] for e in res[s]], 0) for kk in ('flood', 'water')}
        fl.append(iou(tot['flood'])); wa.append(iou(tot['water']))
        if nm != 'base':
            dg = np.sum([res[s][e][nm]['diag'] for e in res[s]], 0); fv.append(100 * dg[2] / max(dg[0], 1))
    b0 = np.mean([iou(np.sum([res[s][e]['base']['flood'] for e in res[s]], 0)) for s in res])
    print(f'{nm:10s} {np.mean(fl):7.4f} {np.mean(fl) - b0:+8.4f} {np.mean(wa):7.4f} {np.mean(fv) if fv else 0:10.2f}')
