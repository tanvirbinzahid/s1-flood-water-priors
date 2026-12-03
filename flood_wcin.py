"""Train-side reference ablation: ESA WorldCover water as an input channel (3-class U-Net, n=212).

mode=wc   : real WorldCover class-80 mask for each chip
mode=rand : the mask of a different (random) chip -- spatial control for "does the location matter"

Protocol matches flood_im3b.py (same 212 labeled chips per seed, 2400 steps, batch 8, D4 aug,
CE + class dice, model selection on validation flood IoU).
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import flood
from flood import UNet, d4
from flood_im import prepg

ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_im'
ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='wc'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--n', type=int, default=212); ap.add_argument('--steps', type=int, default=2400)
ap.add_argument('--pre', action='store_true')   # also feed the pre-event image (5 input channels)
ap.add_argument('--out', default=f'{ROOT}/results_im3b'); ap.add_argument('--eval_every', type=int, default=200)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tag = f'c3{a.mode}{"pre" if a.pre else ""}_S2_n{a.n}_s{a.seed}'; fn = f'{a.out}/{tag}.json'
if os.path.exists(fn): print('exists', fn); raise SystemExit

dev = 'cuda'; st = json.load(open(f'{C}/stats.json'))
flood.MEAN = torch.tensor(st['mean']).view(1, 2, 1, 1); flood.STD = torch.tensor(st['std']).view(1, 2, 1, 1)


def cl(y): return np.where(y < 0, -1, np.clip(y, 0, 2)).astype(np.int8)


def prep3(sar, wc):
    """sar: (B,2,H,W) raw dB; wc: (B,H,W) float in {-1,+1}. Returns (B,3,H,W) normalised."""
    xn = prepg(sar)[0]
    return torch.cat([xn, wc[:, None]], 1)


Xp = np.load(f'{C}/trainpool_X.npy', mmap_mode='r'); Yp = cl(np.load(f'{C}/trainpool_Y.npy'))
okp = np.load(f'{C}/trainpool_ok.npy'); Wp = np.load(f'{C}/trainpool_WC.npy', mmap_mode='r')
Xv = np.load(f'{C}/val_X.npy', mmap_mode='r'); Yv = cl(np.load(f'{C}/val_Y.npy'))
okv = np.load(f'{C}/val_ok.npy'); Wv = np.load(f'{C}/val_WC.npy', mmap_mode='r')
Xt = np.load(f'{C}/test_X.npy', mmap_mode='r'); Yt = cl(np.load(f'{C}/test_Y.npy'))
okt = np.load(f'{C}/test_ok.npy'); Wt = np.load(f'{C}/test_WC.npy', mmap_mode='r')
te_ids = json.load(open(f'{C}/test_ids.json'))
ho = set(l.strip() for l in open(f'{ROOT}/dataset/ImpactMesh-Flood/split/impactmesh_flood_test_holdout.txt'))

torch.manual_seed(a.seed); np.random.seed(a.seed); brng = np.random.RandomState(3000 + a.seed)
rng = np.random.RandomState(1000 + a.seed); pool = np.where(okp)[0]
tr = np.sort(rng.permutation(pool)[:a.n])           # identical labeled chips to the paper's runs
va = np.where(okv)[0]; te = np.where(okt)[0]

def wmask(W, idx, mode):
    """mode='wc': this chip's own WorldCover water; mode='rand': another chip's mask from the same
    split (circular shift by half the split), so the location is wrong but the statistics match."""
    idx = np.asarray(idx)
    src = idx if mode == 'wc' else np.roll(idx, max(1, len(idx) // 2))
    return (np.asarray(W[src]) == 80).astype(np.float32) * 2 - 1


def sar_of(X, idx):
    """Event VV/VH (plus pre-event VV/VH when --pre) for the given chips, read from the memmap."""
    x = np.asarray(X[np.asarray(idx)], dtype=np.float32)      # (n, 4 steps, 2, H, W)
    steps = [2, 1] if a.pre else [2]                           # 2 = event, 1 = pre-event
    return np.concatenate([x[:, t] for t in steps], 1)


Xl = torch.from_numpy(sar_of(Xp, tr)); Yl = torch.from_numpy(Yp[tr]); Wl = torch.from_numpy(wmask(Wp, tr, a.mode))
Yva = Yv[va]
print(tag, 'labeled chips', len(tr), 'events', len({json.load(open(f'{C}/trainpool_ids.json'))[i].split('_')[0] for i in tr}), flush=True)

model = UNet(3 + (2 if a.pre else 0), ncls=3).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps, pct_start=0.1)
scaler = torch.amp.GradScaler()


@torch.no_grad()
def predict(Xm, W, idx, mode, bs=16):
    """Batched inference straight off the memmap: no full-split tensor is held in RAM."""
    model.eval(); P = []
    idx = np.asarray(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        sar = torch.from_numpy(sar_of(Xm, b)).to(dev)
        w = torch.from_numpy(wmask(W, b, mode)).to(dev)
        xn = prep3(sar, w)
        with torch.autocast('cuda', dtype=torch.float16):
            P.append(model(xn).float().argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(P)


def counts(p, y):
    v = y != -1; o = {}
    for nm, pp, tt in (('flood', p == 2, y == 2), ('perm', p == 1, y == 1), ('water', p >= 1, y >= 1)):
        q = pp & v; t = tt & v; o[nm] = [int((q & t).sum()), int((q & ~t).sum()), int((~q & t).sum())]
    return o


def iou(c):
    c = np.array(c); return float(c[0] / max(c.sum(), 1))


best, best_state, hist, t0 = -1, None, [], time.time()
for step in range(1, a.steps + 1):
    model.train(); b = torch.from_numpy(brng.randint(0, len(tr), 8))
    x, y, w = Xl[b].to(dev), Yl[b].to(dev), Wl[b].to(dev)
    k = int(brng.randint(4)); fl = bool(brng.randint(2))
    x, y = d4(x, y, k, fl)
    w = torch.rot90(w[:, None], k, (-2, -1))
    if fl:
        w = w.flip(-1)
    w = w[:, 0]
    xn = prep3(x, w)
    with torch.autocast('cuda', dtype=torch.float16):
        lo = model(xn)
    lo = lo.float(); loss = F.cross_entropy(lo, y.long(), ignore_index=-1); pr = lo.softmax(1); msk = (y != -1).float()
    for k in (1, 2):
        tg = (y == k).float()
        loss = loss + 0.5 * (1 - (2 * (pr[:, k] * tg * msk).sum() + 1) / ((pr[:, k] * msk).sum() + (tg * msk).sum() + 1))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % a.eval_every == 0 or step == a.steps:
        pv = predict(Xv, Wv, va, a.mode); cs = [counts(pv[j], Yva[j]) for j in range(len(va))]
        fl = iou(np.sum([c['flood'] for c in cs], 0)); hist.append((step, float(loss), fl))
        print(tag, step, f'loss {loss.item():.3f} val_flood_iou {fl:.4f} t {time.time() - t0:.0f}s', flush=True)
        if fl > best:
            best = fl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state); torch.save(best_state, f'{ROOT}/models_im/{tag}.pt')
pt = predict(Xt, Wt, te, a.mode); per = [counts(pt[j], Yt[te[j]]) for j in range(len(te))]; hoj = [te_ids[te[j]] in ho for j in range(len(te))]
agg = lambda k, sel: iou(np.sum([per[j][k] for j in range(len(te)) if sel(j)], 0))
res = dict(tag=tag, mode=a.mode, n=a.n, seed=a.seed, val_flood_iou=float(best), hist=hist,
           test_ids=[te_ids[i] for i in te], per_chip=per, holdout=hoj,
           **{f'test_{k}': agg(k, lambda j: True) for k in ('flood', 'perm', 'water')},
           **{f'holdout_{k}': agg(k, lambda j: hoj[j]) for k in ('flood', 'perm', 'water')})
json.dump(res, open(fn, 'w'))
print(tag, 'val_flood', round(best, 4), {k: round(res[f'test_{k}'], 4) for k in ('flood', 'perm', 'water')},
      'holdout', {k: round(res[f'holdout_{k}'], 4) for k in ('flood', 'perm', 'water')})
