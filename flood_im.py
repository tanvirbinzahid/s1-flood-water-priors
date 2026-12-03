"""ImpactMesh-Flood replication: {U-Net, SSL-2} x {post(event step), pre+post(pre-event + event)}; water = class 1|2; -1 ignored.
Usage: python flood_im.py --arch unet|ssl2 --inp post|prepost --n 63 --seed 0
Time steps: 0 pre-month, 1 pre-event, 2 event (= 'post-flood' image), 3 post-event. Per-chip tp/fp/fn saved for per-event analysis."""
import argparse, json, os, time, numpy as np, torch, torch.nn.functional as F
import flood
from flood import UNet, SSLSeg2, d4, prep
ROOT = os.path.dirname(os.path.abspath(__file__)); C = f'{ROOT}/cache_im'

class StoreG:
    """Generic multi-step store: steps given as digit string e.g. '213' -> channels [t2(2), t1(2), t3(2)] raw dB. First digit = event step."""
    def __init__(s, X, steps): s.X, s.st = X, [int(c) for c in steps]
    def __getitem__(s, idx): x = np.asarray(s.X[idx]).astype(np.float32); return np.concatenate([x[:, t] for t in s.st], 1)

def prepg(x):
    t = torch.nan_to_num(x, nan=-30.0).clamp(-40, 10); k = t.shape[1] // 2
    m = flood.MEAN.to(t.device).repeat(1, k, 1, 1); sd = flood.STD.to(t.device).repeat(1, k, 1, 1)
    return (t - m) / sd, torch.ones(t.shape[0], *t.shape[2:], dtype=torch.bool, device=t.device)

def isgen(inp): return inp.startswith('S')

class Store:
    """(B,8,H,W) = [event(2), pre-event(2), nan x4] raw dB, same layout flood.prep expects."""
    def __init__(s, X, pre_step=1, ev_step=2): s.X, s.p, s.e = X, pre_step, ev_step
    def __getitem__(s, idx):
        x = np.asarray(s.X[idx]).astype(np.float32)
        return np.concatenate([x[:, s.e], x[:, s.p], np.full((x.shape[0], 4) + x.shape[-2:], np.nan, np.float32)], 1)

def remap(y): y = y.astype(np.int64); out = np.zeros_like(y); out[(y == 1) | (y == 2)] = 1; out[y == -1] = -1; return out

def counts(pred, y):
    v = y != -1; p = (pred == 1) & v; t = (y == 1) & v
    return [int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())]

@torch.no_grad()
def run_pred(model, S, idx, inp, dev, bs=16):
    model.eval(); P = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(S[idx[i:i + bs]]).to(dev); xn, _ = prepg(x) if isgen(inp) else prep(x, inp)
        with torch.autocast('cuda', dtype=torch.float16): lo = model(xn)
        P.append(lo.float().argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(P)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arch', required=True); ap.add_argument('--inp', required=True)
    ap.add_argument('--n', type=int, required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--out', default=f'{ROOT}/results_im'); ap.add_argument('--eval_every', type=int, default=200); ap.add_argument('--save_model', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tag = f'{a.arch}_{a.inp}_n{a.n}_s{a.seed}'; fn = f'{a.out}/{tag}.json'
    if os.path.exists(fn): print('exists', fn); return
    dev = 'cuda'; st = json.load(open(f'{C}/stats.json')); flood.MEAN = torch.tensor(st['mean']).view(1, 2, 1, 1); flood.STD = torch.tensor(st['std']).view(1, 2, 1, 1)
    Xtr_all = np.load(f'{C}/trainpool_X.npy', mmap_mode='r'); Ytr_all = remap(np.load(f'{C}/trainpool_Y.npy')); oktr = np.load(f'{C}/trainpool_ok.npy')
    rng = np.random.RandomState(1000 + a.seed); pool = np.where(oktr)[0]; tr = np.sort(rng.permutation(pool)[:a.n])
    mk = (lambda X: StoreG(X, a.inp[1:])) if isgen(a.inp) else Store
    Sva = mk(np.load(f'{C}/val_X.npy', mmap_mode='r')); Yva = remap(np.load(f'{C}/val_Y.npy')); va = np.where(np.load(f'{C}/val_ok.npy'))[0]
    Ste = mk(np.load(f'{C}/test_X.npy', mmap_mode='r')); Yte = remap(np.load(f'{C}/test_Y.npy')); ote = np.load(f'{C}/test_ok.npy')
    te_ids = json.load(open(f'{C}/test_ids.json')); ho = set(l.strip() for l in open(f'{ROOT}/dataset/ImpactMesh-Flood/split/impactmesh_flood_test_holdout.txt'))
    te = np.where(ote)[0]
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cin = 2 * len(a.inp[1:]) if isgen(a.inp) else {'post': 2, 'prepost': 4}[a.inp]
    model = (UNet(cin) if a.arch == 'unet' else SSLSeg2(cin, a.arch == 'sslft')).to(dev)
    enc_p = [p for n_, p in model.named_parameters() if n_.startswith('enc.') and p.requires_grad]; oth_p = [p for n_, p in model.named_parameters() if not n_.startswith('enc.') and p.requires_grad]
    steps = a.steps or {63: 1600, 212: 2400, 1000: 3200}[a.n]; base_lr = 1e-3 if a.arch.startswith('ssl') else 2e-3
    opt = torch.optim.AdamW([dict(params=oth_p, lr=base_lr)] + ([dict(params=enc_p, lr=base_lr * 0.1)] if enc_p else []), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in opt.param_groups], total_steps=steps, pct_start=0.1); scaler = torch.amp.GradScaler()
    Xtr = torch.from_numpy(mk(Xtr_all)[tr]); Ytr = torch.from_numpy(Ytr_all[tr]); best, best_state, hist, t0 = -1, None, [], time.time()
    for step in range(1, steps + 1):
        model.train(); b = torch.from_numpy(rng.randint(0, len(tr), a.bs)); x, y = Xtr[b].to(dev), Ytr[b].to(dev)
        x, y = d4(x, y, int(rng.randint(4)), bool(rng.randint(2))); xn, vp = prepg(x) if isgen(a.inp) else prep(x, a.inp); y = y.clone(); y[~vp] = -1
        with torch.autocast('cuda', dtype=torch.float16): lo = model(xn)
        lo = lo.float(); loss = F.cross_entropy(lo, y, ignore_index=-1); pr = lo.softmax(1)[:, 1]; msk = (y != -1).float(); tg = (y == 1).float()
        loss = loss + 1 - (2 * (pr * tg * msk).sum() + 1) / ((pr * msk).sum() + (tg * msk).sum() + 1)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if step % a.eval_every == 0 or step == steps:
            pv = run_pred(model, Sva, va, a.inp, dev); c = np.array(counts(pv, Yva[va])); iou = c[0] / max(c.sum(), 1)
            hist.append((step, float(loss), float(iou))); print(tag, step, f'loss {loss.item():.3f} val_iou {iou:.4f} t {time.time()-t0:.0f}s', flush=True)
            if iou > best: best = iou; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if a.save_model: torch.save(best_state, a.save_model)
    pt = run_pred(model, Ste, te, a.inp, dev)
    per = [counts(pt[j], Yte[i]) for j, i in enumerate(te)]
    res = dict(tag=tag, arch=a.arch, inp=a.inp, n=a.n, seed=a.seed, steps=steps, val_iou=float(best), train_idx=tr.tolist(), hist=hist, secs=time.time() - t0,
               test_ids=[te_ids[i] for i in te], test_counts=per, holdout=[te_ids[i] in ho for i in te])
    def agg(sel):
        c = np.array([per[j] for j in range(len(te)) if sel(j)]).sum(0); return float(c[0] / max(c.sum(), 1))
    res['test_iou'] = agg(lambda j: True); res['holdout_iou'] = agg(lambda j: res['holdout'][j]); res['seen_iou'] = agg(lambda j: not res['holdout'][j])
    json.dump(res, open(fn, 'w')); print(tag, 'val', round(best, 4), 'test', round(res['test_iou'], 4), 'seen', round(res['seen_iou'], 4), 'holdout', round(res['holdout_iou'], 4))

if __name__ == '__main__': main()
