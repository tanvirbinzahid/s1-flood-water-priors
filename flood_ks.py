"""Kuro Siwo (expert-labelled, 3-class) benchmark for 'where should permanent-water knowledge enter a SAR flood model'.

U-Net/ResNet50 (smp), fine-tuned end to end, same protocol as flood_r50.py on ImpactMesh:
  n labelled chips (default 212) drawn from the 27 official training events, 2400 steps, batch 8, D4 aug, CE + soft
  Dice, checkpoint on flood IoU of the official validation events (event-disjoint), SSL4EO S1 normalisation.
Inputs (--inp):
  ev      event image (VV,VH)
  evpre   event + first pre-event image (4 ch)
  evwc    event + WorldCover water (class 80) as a binary channel
  evrand  event + WorldCover water of ANOTHER chip (spatial-information control)
  evprem  event + first pre-event image, radiometrically matched per event: each pre-event band shifted by
          q75(event) - q75(pre-event) over the event's chips (no labels; statistic chosen on training events by
          match_select.py; shifts precomputed by ks_preshift.py in cache_ks/test_GRD/pre_shift_q75.json)
  evoracle event + TRUE permanent-water label as a binary channel (upper bound for any reference channel)
  evdiff   event + explicit dB difference (event - raw pre-event), no matching: does differencing remove radiometric drift?
  evpremor matched pre-event (as evprem) + TRUE permanent-water label channel: does the pre-event image add beyond perfect water knowledge?
  evwcshift event + WorldCover water rolled 32 px diagonally (wrap-around, same water fraction; translated-map control)
  evrandm event + WorldCover water of the chip from a DIFFERENT event with the closest water fraction (ks_wc_match.py)
  evpm    event + pre-event-derived water mask: matched pre-event image (as evprem), box-smoothed (replicate padding),
          thresholded by the rule chosen on training events (ks_premask_rule.py -> cache_ks/test_GRD/pre_mask_rule.json)
Init (--init): rand | moco (SSL4EO-S12 S1 MoCo). Extra non-SAR channels get zero-initialised first-conv weights.
Test: official Kuro Siwo test split (10 events), all chips. Saves per-event confusion counts for event-level stats,
plus WorldCover-suppression counts for ev / evpre models (flood logit vetoed where WorldCover = 80).
--extra_sup adds soft suppression (flood logit - beta on WorldCover water, beta = 1, 2, 4) and oracle suppression (veto
on the true permanent-water label); --save_ckpt saves the selected checkpoint to models_ks/<tag>.pt.
Usage: python flood_ks.py --inp ev --init moco --seed 0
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

ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_ks'
# Official BlackBench event split (Orion-AI-Lab/KuroSiwo configs/train/data_config.json). The HF webdataset
# 'test_GRD' holds all 43 events (train_GRD is a pixel-identical subset), so every split is drawn from test_GRD by event.
TRAIN_ACTS = [130, 470, 555, 118, 174, 324, 421, 554, 427, 518, 502, 498, 497, 496, 492, 147, 267, 273, 275, 417, 567,
              1111011, 1111004, 1111009, 1111010, 1111006, 1111005]
VAL_ACTS = [514, 559, 279, 520, 437, 1111003, 1111008]
TEST_ACTS = [321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013]
ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True, choices=['ev', 'evpre', 'evpre2', 'evwc', 'evrand', 'evprewc', 'evprem', 'evoracle', 'evwcshift', 'evrandm', 'evpm', 'evpremor', 'evdiff'])
ap.add_argument('--extra_sup', action='store_true'); ap.add_argument('--save_ckpt', action='store_true')
ap.add_argument('--batch', type=int, default=8)
ap.add_argument('--init', default='moco', choices=['rand', 'moco'])
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=212)
ap.add_argument('--steps', type=int, default=2400); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--eval_every', type=int, default=200); ap.add_argument('--nval', type=int, default=800)
ap.add_argument('--fold', type=int, default=-1, help='>=0: event-grouped CV fold from cache_ks/test_GRD/cv_folds.json (ks_cv_folds.py)'); ap.add_argument('--test_limit', type=int, default=0, help='smoke tests only'); ap.add_argument('--out', default=f'{ROOT}/results_ks')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if a.fold >= 0:                 # replace the official split by an event-grouped CV fold (test/val/train event lists)
    _F = json.load(open(f'{C}/test_GRD/cv_folds.json'))['folds'][str(a.fold)]
    TRAIN_ACTS, VAL_ACTS, TEST_ACTS = [int(e) for e in _F['train']], [int(e) for e in _F['val']], [int(e) for e in _F['test']]
tag = f'ks_{a.init}_{a.inp}_n{a.n if a.n > 0 else "all"}_s{a.seed}' + (f'_cv{a.fold}' if a.fold >= 0 else ''); fn = f'{a.out}/{tag}.json'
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
    X = np.memmap(f'{C}/{split}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
    Y = np.memmap(f'{C}/{split}/Y.i8', np.int8, 'r', shape=(N, 224, 224))     # class 3 = unlabelled: use lab()
    W = np.memmap(f'{C}/{split}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
    return M['samples'], X, Y, W


def lab(y):   # official code ignores class 3 (ignore_index=3) in loss and metrics
    y = np.asarray(y).copy(); y[y == 3] = -1; return y


Str, Xtr, Ytr, Wtr = load('test_GRD'); Ste, Xte, Yte, Wte = Str, Xtr, Ytr, Wtr
ev = np.array([s['actid'] for s in Str]); ok = np.array([s['valid_frac'] >= 0.5 for s in Str])
pool = np.where(ok & np.isin(ev, TRAIN_ACTS))[0]
vpool = np.where(ok & np.isin(ev, VAL_ACTS))[0]
tpool = np.where(np.isin(ev, TEST_ACTS))[0]                                 # all official test chips
tr = np.sort(np.random.RandomState(1000 + a.seed).permutation(pool)[:a.n]) if a.n > 0 else pool   # n<=0: all chips
va = np.sort(np.random.RandomState(7).permutation(vpool)[:a.nval])          # same val chips for every run
te = tpool if not a.test_limit else np.sort(np.random.RandomState(0).permutation(tpool)[:a.test_limit])
assert not set(ev[tr]) & set(TEST_ACTS + VAL_ACTS) and not set(ev[va]) & set(TEST_ACTS)
cin = {'ev': 2, 'evpre': 4, 'evpre2': 6, 'evwc': 3, 'evrand': 3, 'evprewc': 5, 'evprem': 4, 'evoracle': 3, 'evwcshift': 3, 'evrandm': 3, 'evpm': 3, 'evpremor': 5, 'evdiff': 4}[a.inp]
SUP = a.inp in ('ev', 'evpre', 'evpre2', 'evprem')


WCMAP = np.load(f'{C}/test_GRD/wc_match.npy') if a.inp == 'evrandm' else None
WROLL = 32
if a.inp == 'evpm':
    RULE = json.load(open(f'{C}/test_GRD/pre_mask_rule.json'))


def wsrc(idx, N):            # which chip's WorldCover map to use
    idx = np.asarray(idx)
    return shift(N)(idx) if a.inp == 'evrand' else (WCMAP[idx] if a.inp == 'evrandm' else idx)


def wpost(m):                # numpy bool (B,H,W): translated-map control
    return np.roll(m, (WROLL, WROLL), axis=(-2, -1)) if a.inp == 'evwcshift' else m


def premask(pre_db):         # torch (B,2,H,W) matched pre-event dB -> (B,1,H,W) float mask
    k = RULE['kernel']
    if k > 1:
        pre_db = F.avg_pool2d(F.pad(pre_db, (k // 2,) * 4, mode='replicate'), k, stride=1)
    vv, vh = pre_db[:, 0] < RULE['vv_thr'], pre_db[:, 1] < RULE['vh_thr']
    return {'VV': vv, 'VH': vh, 'both': vv & vh}[RULE['band']].float()[:, None]


if a.inp in ('evprem', 'evpm', 'evpremor'):          # per-chip copy of its event's (VV, VH) shift, so train and test chips index it alike
    _sh = json.load(open(f'{C}/test_GRD/pre_shift_q75.json'))
    SH = np.array([_sh[str(int(e))] for e in ev], np.float32)


def batch(X, W, idx, rand_W=None, Y=None):
    """float32 tensor on GPU, SAR channels normalised, optional binary WorldCover water channel."""
    x = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)).to(dev)            # (B,3,2,H,W)
    parts = [(x[:, 0] - MEAN) / STD]
    if a.inp in ('evpre', 'evpre2', 'evprewc'):
        parts.append((x[:, 1] - MEAN) / STD)
    if a.inp == 'evdiff':
        parts.append((x[:, 0] - x[:, 1]) / STD)
    if a.inp in ('evprem', 'evpremor'):
        parts.append((x[:, 1] + torch.from_numpy(SH[np.asarray(idx)]).to(dev)[:, :, None, None] - MEAN) / STD)
    if a.inp == 'evpre2':
        parts.append((x[:, 2] - MEAN) / STD)
    if a.inp in ('evwc', 'evrand', 'evprewc', 'evwcshift', 'evrandm'):
        src = wsrc(idx, len(META))
        parts.append(torch.from_numpy(wpost(np.asarray(W[src]) == 80).astype(np.float32)).to(dev)[:, None])
    if a.inp == 'evpm':
        parts.append(premask(x[:, 1] + torch.from_numpy(SH[np.asarray(idx)]).to(dev)[:, :, None, None]))
    if a.inp in ('evoracle', 'evpremor'):
        parts.append(torch.from_numpy((lab(Y[idx]) == 1).astype(np.float32)).to(dev)[:, None])
    return torch.cat(parts, 1)


def shift(N):            # control: the WorldCover mask of the chip half a split away (same map, wrong place)
    return lambda idx: (np.asarray(idx) + N // 2) % N


model = smp.Unet('resnet50', encoder_weights=None, in_channels=cin, classes=3)
if a.init == 'moco':
    from torchgeo.models import ResNet50_Weights
    sd = {k: v for k, v in ResNet50_Weights.SENTINEL1_ALL_MOCO.get_state_dict(progress=False).items() if not k.startswith('fc.')}
    k1 = sd['conv1.weight']; extra = cin - 2
    if a.inp in ('evpre', 'evpre2', 'evprem', 'evdiff'):
        k = cin // 2; sd['conv1.weight'] = torch.cat([k1] * k, 1) / k
    elif a.inp in ('evprewc', 'evpremor'):
        sd['conv1.weight'] = torch.cat([k1 / 2, k1 / 2, torch.zeros(k1.shape[0], 1, *k1.shape[2:])], 1)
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
    """Aggregate counts per event id: {actid: {'base': cnt, 'sup': cnt}}."""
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
            e = out.setdefault(int(META[k]['actid']), {'base': None, 'sup': None})
            for nm, p in preds:
                c = cnt(p[j], y[j]); e[nm] = c if e.get(nm) is None else {m: e[nm][m] + c[m] for m in c}
    return out


def tot(per_ev, key='base'):
    return {m: iou(sum(per_ev[e][key][m] for e in per_ev)) for m in ('flood', 'perm', 'water', 'nw')}


LAZY = len(tr) > 5000          # full training set (~29 GB) is streamed from disk with a prefetch thread
if not LAZY:
    Xl = torch.from_numpy(np.asarray(Xtr[tr], dtype=np.float16)); Yl = torch.from_numpy(lab(Ytr[tr]))
    Wl = torch.from_numpy(wpost(np.asarray(Wtr[wsrc(tr, len(Str))]) == 80))


def fetch(bi):
    if not LAZY:
        return Xl[bi], Yl[bi], Wl[bi], tr[bi]
    idx = tr[bi]; o = np.argsort(idx); s_ = idx[o]; inv = np.argsort(o)        # sorted disk reads, original order back
    X = np.asarray(Xtr[s_], dtype=np.float16)[inv]; Y = lab(Ytr[s_])[inv]
    W = wpost(np.asarray(Wtr[wsrc(s_, len(Str))]) == 80)[inv]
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
META = Str; rW_tr = shift(len(Str))
for step in range(1, a.steps + 1):
    model.train(); xb, yb, wb, gidx, rot, flp = next_batch()
    xs = xb.to(dev).float(); y = yb.to(dev).long()
    x = [(xs[:, 0] - MEAN) / STD]
    if a.inp in ('evpre', 'evpre2', 'evprewc'):
        x.append((xs[:, 1] - MEAN) / STD)
    if a.inp == 'evdiff':
        x.append((xs[:, 0] - xs[:, 1]) / STD)
    if a.inp in ('evprem', 'evpremor'):
        x.append((xs[:, 1] + torch.from_numpy(SH[gidx]).to(dev)[:, :, None, None] - MEAN) / STD)
    if a.inp == 'evpre2':
        x.append((xs[:, 2] - MEAN) / STD)
    if a.inp in ('evwc', 'evrand', 'evprewc', 'evwcshift', 'evrandm'):
        x.append(wb.to(dev).float()[:, None])
    if a.inp == 'evpm':
        x.append(premask(xs[:, 1] + torch.from_numpy(SH[gidx]).to(dev)[:, :, None, None]))
    if a.inp in ('evoracle', 'evpremor'):
        x.append((y == 1).float()[:, None])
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
        fl = tot(run(Xtr, Ytr, Wtr, va, rand_W=rW_tr))['flood']; hist.append((step, float(loss), fl))
        print(tag, step, f'loss {loss.item():.3f} val_flood {fl:.4f} t {time.time()-t0:.0f}s', flush=True)
        if fl > best:
            best = fl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state); META = Ste
if a.save_ckpt:
    os.makedirs(f'{ROOT}/models_ks', exist_ok=True); torch.save(best_state, f'{ROOT}/models_ks/{tag}.pt')
per_ev = run(Xte, Yte, Wte, te, sup=SUP, rand_W=shift(len(Ste)))
res = dict(tag=tag, inp=a.inp, init=a.init, n=a.n, seed=a.seed, val_flood=best, hist=hist, secs=time.time() - t0,
           n_test=int(len(te)), test=tot(per_ev),
           test_sup=tot(per_ev, 'sup') if SUP else None, batch=a.batch,
           test_extra={k: tot(per_ev, k) for k in ('sup_soft1', 'sup_soft2', 'sup_soft4', 'sup_oracle')} if SUP and a.extra_sup else None, steps=a.steps, n_train=int(len(tr)),
           per_event={str(e): {k: ({m: v[m].tolist() for m in v} if v is not None else None) for k, v in d.items()} for e, d in per_ev.items()})
json.dump(res, open(fn, 'w'))
print(tag, 'val', round(best, 4), 'test', {k: round(v, 4) for k, v in res['test'].items()},
      'sup', {k: round(v, 4) for k, v in res['test_sup'].items()} if res['test_sup'] else '', f"{res['secs']:.0f}s")
