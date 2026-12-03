"""GEOID-Flood (3-class: dry / permanent water / flood) benchmark, same protocol as flood_ks.py (Kuro Siwo).

U-Net/ResNet50 (smp), fine-tuned end to end: n labelled chips (default 212) drawn from train-split chips (valid_frac>=0.5),
2400 steps, batch 8, D4 aug, CE + soft Dice, checkpoint on flood IoU of the val split chips, SSL4EO S1 normalisation.
Data: cache_geoid/{train,val,test,heldout}: X (N,2,2,224,224) = [post(event), pre] x [VV,VH] dB, Y (0 dry,1 perm water,2 flood,
3 ignore -> -1), WC (WorldCover, 80 = water).
Inputs (--inp): ev | evwc (event + WC water) | evpre (event + pre) | evprem (pre shifted by per-event q75 shift from
geoid_preshift.py -> cache_geoid/pre_shift_q75.json) | evrand (WC water of another chip, as flood_ks).
Test: ALL chips of the test split ('test') and ALL chips of the heldout split ('heldout'), per-event confusion counts
(per_event, per_event_heldout), WorldCover suppression counts (test_sup, heldout_sup) for ev / evpre / evprem.
--extra_sup: soft (beta 1,2,4) + oracle (label==1) suppression; --save_ckpt -> models_geoid/<tag>.pt.
Usage: python flood_geoid.py --inp ev --init moco --seed 0
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from flood import d4

ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_geoid'
ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True, choices=['ev', 'evpre', 'evwc', 'evrand', 'evprem'])
ap.add_argument('--extra_sup', action='store_true'); ap.add_argument('--save_ckpt', action='store_true')
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--init', default='moco', choices=['rand', 'moco'])
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=212)
ap.add_argument('--steps', type=int, default=2400); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--eval_every', type=int, default=200); ap.add_argument('--nval', type=int, default=800)
ap.add_argument('--test_limit', type=int, default=0, help='smoke tests only'); ap.add_argument('--out', default=f'{ROOT}/results_geoid')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tag = f'geoid_{a.init}_{a.inp}_n{a.n if a.n > 0 else "all"}_s{a.seed}'; fn = f'{a.out}/{tag}.json'
if os.path.exists(fn):
    print('exists', fn); raise SystemExit
torch.set_num_threads(2)
DUTY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_duty.txt')
def gpu_duty():   # target GPU busy fraction, editable live in gpu_duty.txt (default 0.65)
    try:
        return min(1.0, max(0.1, float(open(DUTY_FILE).read().strip())))
    except Exception:
        return 0.65
DUTY = gpu_duty(); _t_step = time.time(); dev = 'cuda'
MEAN = torch.tensor([-12.59, -20.26], device=dev).view(1, 2, 1, 1); STD = torch.tensor([5.26, 5.91], device=dev).view(1, 2, 1, 1)


def load(split):
    M = json.load(open(f'{C}/{split}/meta.json')); N = M['N']
    X = np.memmap(f'{C}/{split}/X.f16', np.float16, 'r', shape=(N, 2, 2, 224, 224))
    Y = np.memmap(f'{C}/{split}/Y.i8', np.int8, 'r', shape=(N, 224, 224))     # class 3 = unlabelled: use lab()
    W = np.memmap(f'{C}/{split}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
    return M['samples'], X, Y, W


def lab(y):   # class 3 (ignore) -> -1, ignored in loss and metrics
    y = np.asarray(y).copy(); y[y == 3] = -1; return y


Str, Xtr, Ytr, Wtr = load('train'); Sva, Xva, Yva, Wva = load('val'); Ste, Xte, Yte, Wte = load('test'); Sho, Xho, Yho, Who = load('heldout')
ev = np.array([s['event_id'] for s in Str]); ok = np.array([s['valid_frac'] >= 0.5 for s in Str])
evv = np.array([s['event_id'] for s in Sva]); eve = np.array([s['event_id'] for s in Ste]); evh = np.array([s['event_id'] for s in Sho])
pool = np.where(ok)[0]                                                      # train chips with valid_frac >= 0.5
vpool = np.where(np.array([s['valid_frac'] >= 0.5 for s in Sva]))[0]       # val chips with valid_frac >= 0.5 (as flood_ks)
tpool = np.arange(len(Ste)); hpool = np.arange(len(Sho))                    # ALL test / heldout chips
tr = np.sort(np.random.RandomState(1000 + a.seed).permutation(pool)[:a.n]) if a.n > 0 else pool   # n<=0: all chips
va = np.sort(np.random.RandomState(7).permutation(vpool)[:a.nval])          # same val chips for every run
te = tpool if not a.test_limit else np.sort(np.random.RandomState(0).permutation(tpool)[:a.test_limit])
ho = hpool if not a.test_limit else np.sort(np.random.RandomState(0).permutation(hpool)[:a.test_limit])
# GEOID's AoI split shares events across splits (event-level disjointness does NOT hold), so assert tile-level disjointness
_tl = lambda S_, i_=None: {S_[k]['tile'] for k in (range(len(S_)) if i_ is None else i_)}
assert not _tl(Str, tr) & (_tl(Ste) | _tl(Sho) | _tl(Sva)) and not _tl(Ste) & _tl(Sho)
cin = {'ev': 2, 'evpre': 4, 'evwc': 3, 'evrand': 3, 'evprem': 4}[a.inp]
SUP = a.inp in ('ev', 'evpre', 'evprem')

if a.inp == 'evprem':          # per-chip copy of its event's (VV, VH) shift, per split
    _sh = json.load(open(f'{C}/pre_shift_q75.json'))
    SHS = {nm: np.array([_sh[e] for e in E_], np.float32) for nm, E_ in (('train', ev), ('val', evv), ('test', eve), ('heldout', evh))}
    SH = SHS['train']


def wsrc(idx, N):            # which chip's WorldCover map to use
    idx = np.asarray(idx)
    return shift(N)(idx) if a.inp == 'evrand' else idx


def batch(X, W, idx, rand_W=None, Y=None):
    """float32 tensor on GPU, SAR channels normalised, optional binary WorldCover water channel."""
    x = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)).to(dev)            # (B,2,2,H,W) = [event, pre]
    parts = [(x[:, 0] - MEAN) / STD]
    if a.inp == 'evpre':
        parts.append((x[:, 1] - MEAN) / STD)
    if a.inp == 'evprem':
        parts.append((x[:, 1] + torch.from_numpy(SH[np.asarray(idx)]).to(dev)[:, :, None, None] - MEAN) / STD)
    if a.inp in ('evwc', 'evrand'):
        src = wsrc(idx, len(META))
        parts.append(torch.from_numpy((np.asarray(W[src]) == 80).astype(np.float32)).to(dev)[:, None])
    return torch.cat(parts, 1)


def shift(N):            # control: the WorldCover mask of the chip half a split away (same map, wrong place)
    return lambda idx: (np.asarray(idx) + N // 2) % N


model = smp.Unet('resnet50', encoder_weights=None, in_channels=cin, classes=3)
if a.init == 'moco':
    from torchgeo.models import ResNet50_Weights
    sd = {k: v for k, v in ResNet50_Weights.SENTINEL1_ALL_MOCO.get_state_dict(progress=False).items() if not k.startswith('fc.')}
    k1 = sd['conv1.weight']; extra = cin - 2
    if a.inp in ('evpre', 'evprem'):
        k = cin // 2; sd['conv1.weight'] = torch.cat([k1] * k, 1) / k
    elif extra:
        sd['conv1.weight'] = torch.cat([k1, torch.zeros(k1.shape[0], extra, *k1.shape[2:])], 1)
    r = torch.nn.Module.load_state_dict(model.encoder, sd, strict=False); assert not r.missing_keys, r.missing_keys[:5]
model = model.to(dev)
enc_p = list(model.encoder.parameters()); ids = {id(p) for p in enc_p}; oth_p = [p for p in model.parameters() if id(p) not in ids]
enc_lr = a.lr * (0.1 if a.init != 'rand' else 1.0)
opt = torch.optim.AdamW([dict(params=oth_p, lr=a.lr), dict(params=enc_p, lr=enc_lr)], weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, enc_lr], total_steps=a.steps, pct_start=0.1)
scaler = torch.amp.GradScaler(); torch.manual_seed(a.seed); brng = np.random.RandomState(3000 + a.seed)


def cnt(p, y):
    v = y >= 0; o = {}
    for nm, pp, tt in (('flood', p == 2, y == 2), ('perm', p == 1, y == 1), ('water', p >= 1, y >= 1), ('nw', p == 0, y == 0)):
        q = pp & v; t = tt & v; o[nm] = np.array([(q & t).sum(), (q & ~t).sum(), (~q & t).sum()], np.int64)
    return o


def iou(c):
    return float(c[0] / max(c.sum(), 1))


@torch.no_grad()
def run(X, Y, W, idx, sup=False, bs=32, rand_W=None):
    """Aggregate counts per event id: {event_id: {'base': cnt, 'sup': cnt}}."""
    model.eval(); out = {}
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        with torch.autocast('cuda', dtype=torch.float16):
            lo = model(batch(X, W, b, rand_W, Y)).float()
        pb = lo.argmax(1).cpu().numpy(); y = lab(Y[b]); preds = [('base', pb)]
        if sup:
            wc = torch.from_numpy(np.asarray(W[b]) == 80).to(dev)
            if a.extra_sup:
                for beta in (1, 2, 4):                                     # soft prior: lower the flood logit by beta
                    l2 = lo.clone(); l2[:, 2] = l2[:, 2] - beta * wc.float(); preds.append((f'sup_soft{beta}', l2.argmax(1).cpu().numpy()))
                orc = torch.from_numpy(y == 1).to(dev)                     # oracle: veto on the TRUE permanent-water label
                l2 = lo.clone(); l2[:, 2] = torch.where(orc, torch.full_like(l2[:, 2], -1e9), l2[:, 2])
                preds.append(('sup_oracle', l2.argmax(1).cpu().numpy()))
            lo[:, 2] = torch.where(wc, torch.full_like(lo[:, 2], -1e9), lo[:, 2]); preds.append(('sup', lo.argmax(1).cpu().numpy()))
        for j, k in enumerate(b):
            e = out.setdefault(str(META[k]['event_id']), {'base': None, 'sup': None})
            for nm, p in preds:
                c = cnt(p[j], y[j]); e[nm] = c if e.get(nm) is None else {m: e[nm][m] + c[m] for m in c}
    return out


def tot(per_ev, key='base'):
    return {m: iou(sum(per_ev[e][key][m] for e in per_ev)) for m in ('flood', 'perm', 'water', 'nw')}


LAZY = len(tr) > 5000          # full training set is streamed from disk with a prefetch thread
if not LAZY:
    Xl = torch.from_numpy(np.asarray(Xtr[tr], dtype=np.float16)); Yl = torch.from_numpy(lab(Ytr[tr]))
    Wl = torch.from_numpy((np.asarray(Wtr[wsrc(tr, len(Str))]) == 80))


def fetch(bi):
    if not LAZY:
        return Xl[bi], Yl[bi], Wl[bi], tr[bi]
    idx = tr[bi]; o = np.argsort(idx); s_ = idx[o]; inv = np.argsort(o)        # sorted disk reads, original order back
    X = np.asarray(Xtr[s_], dtype=np.float16)[inv]; Y = lab(Ytr[s_])[inv]
    W = (np.asarray(Wtr[wsrc(s_, len(Str))]) == 80)[inv]
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(W), idx


def draw():                    # same RNG order as the original loop: batch indices, then rotation, then flip
    bi = brng.randint(0, len(tr), a.batch); d = fetch(bi)
    return d + (int(brng.randint(4)), bool(brng.randint(2)))


if LAZY:
    import queue, threading
    Q = queue.Queue(maxsize=6)
    threading.Thread(target=lambda: [Q.put(draw()) for _ in range(a.steps)], daemon=True).start()
    next_batch = Q.get
else:
    next_batch = draw
best, best_state, hist, t0 = -1, None, [], time.time()
META = Sva; rW_tr = shift(len(Sva))   # validation chips come from the val split
if a.inp == 'evprem': SH = SHS['val']
for step in range(1, a.steps + 1):
    model.train(); xb, yb, wb, gidx, rot, flp = next_batch()
    xs = xb.to(dev).float(); y = yb.to(dev).long()
    x = [(xs[:, 0] - MEAN) / STD]
    if a.inp == 'evpre':
        x.append((xs[:, 1] - MEAN) / STD)
    if a.inp == 'evprem':
        x.append((xs[:, 1] + torch.from_numpy(SHS['train'][gidx]).to(dev)[:, :, None, None] - MEAN) / STD)
    if a.inp in ('evwc', 'evrand'):
        x.append(wb.to(dev).float()[:, None])
    x = torch.cat(x, 1); x, y = d4(x, y, rot, flp)
    with torch.autocast('cuda', dtype=torch.float16):
        lo = model(x)
    lo = lo.float(); loss = F.cross_entropy(lo, y, ignore_index=-1); pr = lo.softmax(1); msk = (y >= 0).float()
    for k in (1, 2):
        tg = (y == k).float(); loss = loss + 0.5 * (1 - (2 * (pr[:, k] * tg * msk).sum() + 1) / ((pr[:, k] * msk).sum() + (tg * msk).sum() + 1))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    torch.cuda.synchronize(); _busy = time.time() - _t_step          # duty-cycle limiter: GPU busy ~DUTY of the time
    if DUTY < 1: time.sleep(_busy * (1 - DUTY) / DUTY)
    if step % 100 == 0: DUTY = gpu_duty()
    _t_step = time.time()
    if step % a.eval_every == 0 or step == a.steps:
        fl = tot(run(Xva, Yva, Wva, va, rand_W=rW_tr))['flood']; hist.append((step, float(loss), fl))
        print(tag, step, f'loss {loss.item():.3f} val_flood {fl:.4f} t {time.time()-t0:.0f}s', flush=True)
        if fl > best:
            best = fl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
if a.save_ckpt:
    os.makedirs(f'{ROOT}/models_geoid', exist_ok=True); torch.save(best_state, f'{ROOT}/models_geoid/{tag}.pt')
META = Ste
if a.inp == 'evprem': SH = SHS['test']
per_ev = run(Xte, Yte, Wte, te, sup=SUP, rand_W=shift(len(Ste)))
META = Sho
if a.inp == 'evprem': SH = SHS['heldout']
per_ho = run(Xho, Yho, Who, ho, sup=SUP, rand_W=shift(len(Sho)))
def _pe(p):
    return {str(e): {k: ({m: v[m].tolist() for m in v} if v is not None else None) for k, v in d.items()} for e, d in p.items()}
_ex = ('sup_soft1', 'sup_soft2', 'sup_soft4', 'sup_oracle')
res = dict(tag=tag, inp=a.inp, init=a.init, n=a.n, seed=a.seed, val_flood=best, hist=hist, secs=time.time() - t0,
           n_test=int(len(te)), test=tot(per_ev),
           test_sup=tot(per_ev, 'sup') if SUP else None, batch=a.batch,
           test_extra={k: tot(per_ev, k) for k in _ex} if SUP and a.extra_sup else None, steps=a.steps, n_train=int(len(tr)),
           per_event=_pe(per_ev),
           n_heldout=int(len(ho)), heldout=tot(per_ho), heldout_sup=tot(per_ho, 'sup') if SUP else None,
           heldout_extra={k: tot(per_ho, k) for k in _ex} if SUP and a.extra_sup else None, per_event_heldout=_pe(per_ho))
json.dump(res, open(fn, 'w'))
print(tag, 'val', round(best, 4), 'test', {k: round(v, 4) for k, v in res['test'].items()},
      'sup', {k: round(v, 4) for k, v in res['test_sup'].items()} if res['test_sup'] else '',
      'heldout', {k: round(v, 4) for k, v in res['heldout'].items()}, f"{res['secs']:.0f}s")
