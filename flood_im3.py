"""Three-class ImpactMesh (0 no water, 1 permanent, 2 flood water): U-Net, inputs S2 (event only) / S21 (pre-event + event). n=212, seeds 0-2.
Reports flood-water IoU (class 2), permanent IoU (class 1), binary water IoU (1|2), per-chip counts for event analysis."""
import argparse, json, os, time, numpy as np, torch, torch.nn.functional as F
import flood
from flood import UNet, SSLSeg2, d4
from flood_im import StoreG, prepg
ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_im'
ap = argparse.ArgumentParser(); ap.add_argument('--inp', required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n', type=int, default=212)
ap.add_argument('--steps', type=int, default=2400); ap.add_argument('--arch', default='unet'); ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--out_tag', default='c3'); ap.add_argument('--out', default=f'{ROOT}/results_im3'); ap.add_argument('--eval_every', type=int, default=200)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tag = f'{a.out_tag}_{a.inp}_n{a.n}_s{a.seed}'; fn = f'{a.out}/{tag}.json'
if os.path.exists(fn): print('exists', fn); raise SystemExit
dev = 'cuda'; st = json.load(open(f'{C}/stats.json')); flood.MEAN = torch.tensor(st['mean']).view(1, 2, 1, 1); flood.STD = torch.tensor(st['std']).view(1, 2, 1, 1)
steps_s = a.inp[1:]; mk = lambda X: StoreG(X, steps_s)
def cl(y): return np.where(y < 0, -1, np.clip(y, 0, 2)).astype(np.int64)
Xp = np.load(f'{C}/trainpool_X.npy', mmap_mode='r'); Yp = cl(np.load(f'{C}/trainpool_Y.npy')); okp = np.load(f'{C}/trainpool_ok.npy')
rng = np.random.RandomState(1000 + a.seed); pool = np.where(okp)[0]; tr = np.sort(rng.permutation(pool)[:a.n])   # same labeled chips as the binary runs
Sva = mk(np.load(f'{C}/val_X.npy', mmap_mode='r')); Yva = cl(np.load(f'{C}/val_Y.npy')); va = np.where(np.load(f'{C}/val_ok.npy'))[0]
Ste = mk(np.load(f'{C}/test_X.npy', mmap_mode='r')); Yte = cl(np.load(f'{C}/test_Y.npy')); te = np.where(np.load(f'{C}/test_ok.npy'))[0]
te_ids = json.load(open(f'{C}/test_ids.json')); ho = set(l.strip() for l in open(f'{ROOT}/dataset/ImpactMesh-Flood/split/impactmesh_flood_test_holdout.txt'))
torch.manual_seed(a.seed); np.random.seed(a.seed); brng = np.random.RandomState(3000 + a.seed)
model = (UNet(2 * len(steps_s), ncls=3) if a.arch == 'unet' else SSLSeg2(2 * len(steps_s), False, ncls=3)).to(dev); opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1); scaler = torch.amp.GradScaler()
@torch.no_grad()
def pred(S, idx, bs=16):
    model.eval(); P = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(S[idx[i:i + bs]]).to(dev); xn, _ = prepg(x)
        with torch.autocast('cuda', dtype=torch.float16): P.append(model(xn).float().argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(P)
def counts(p, y):
    v = y != -1; o = {}
    for nm, pp, tt in (('flood', p == 2, y == 2), ('perm', p == 1, y == 1), ('water', p >= 1, y >= 1)):
        q = pp & v; t = tt & v; o[nm] = [int((q & t).sum()), int((q & ~t).sum()), int((~q & t).sum())]
    return o
def iou(c): c = np.array(c); return float(c[0] / max(c.sum(), 1))
Xl = torch.from_numpy(mk(Xp)[tr]); Yl = torch.from_numpy(Yp[tr]); best, best_state, hist, t0 = -1, None, [], time.time()
for step in range(1, a.steps + 1):
    model.train(); b = torch.from_numpy(brng.randint(0, len(tr), 8)); x, y = Xl[b].to(dev), Yl[b].to(dev); x, y = d4(x, y, int(brng.randint(4)), bool(brng.randint(2))); xn, _ = prepg(x)
    with torch.autocast('cuda', dtype=torch.float16): lo = model(xn)
    lo = lo.float(); loss = F.cross_entropy(lo, y, ignore_index=-1); pr = lo.softmax(1); msk = (y != -1).float()
    for k in (1, 2):
        tg = (y == k).float(); loss = loss + 0.5 * (1 - (2 * (pr[:, k] * tg * msk).sum() + 1) / ((pr[:, k] * msk).sum() + (tg * msk).sum() + 1))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % a.eval_every == 0 or step == a.steps:
        pv = pred(Sva, va); cs = [counts(pv[j], Yva[i]) for j, i in enumerate(va)]; fl = iou(np.sum([c['flood'] for c in cs], 0)); hist.append((step, float(loss), fl))
        print(tag, step, f'loss {loss.item():.3f} val_flood_iou {fl:.4f} t {time.time()-t0:.0f}s', flush=True)
        if fl > best: best = fl; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state); torch.save(best_state, f'{ROOT}/models_im/{a.out_tag}_{a.inp}_n{a.n}_s{a.seed}.pt'); pt = pred(Ste, te); per = [counts(pt[j], Yte[i]) for j, i in enumerate(te)]; hoj = [te_ids[i] in ho for i in te]
agg = lambda k, sel: iou(np.sum([per[j][k] for j in range(len(te)) if sel(j)], 0))
res = dict(tag=tag, inp=a.inp, n=a.n, seed=a.seed, val_flood_iou=float(best), hist=hist, test_ids=[te_ids[i] for i in te], per_chip=per, holdout=hoj,
           **{f'test_{k}': agg(k, lambda j: True) for k in ('flood', 'perm', 'water')}, **{f'holdout_{k}': agg(k, lambda j: hoj[j]) for k in ('flood', 'perm', 'water')})
json.dump(res, open(fn, 'w')); print(tag, 'val_flood', round(best, 4), {k: round(res[f'test_{k}'], 4) for k in ('flood', 'perm', 'water')}, 'holdout', {k: round(res[f'holdout_{k}'], 4) for k in ('flood', 'perm', 'water')})
