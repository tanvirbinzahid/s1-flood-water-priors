"""Suppression across architectures, per-seed IoU with the manuscript's conventions.

For every arm and seed: predict test chips, then optionally hard-suppress the flood logit wherever
ESA WorldCover says class 80 (permanent water). Reports mean over seeds of the per-seed IoU,
with 'test' covering ALL test chips and 'holdout' the unseen-event subset.

Arms: event-only U-Net (2 ch), stacked U-Net (event+pre, 4 ch), Siamese bi-temporal net.
"""
import glob
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flood import UNet, Block
from flood_im import prepg
import flood

C = 'cache_im'; DEV = 'cuda'
torch.set_num_threads(2)
st = json.load(open(f'{C}/stats.json'))
flood.MEAN = torch.tensor(st['mean']).view(1, 2, 1, 1); flood.STD = torch.tensor(st['std']).view(1, 2, 1, 1)
X = np.load(f'{C}/test_X.npy', mmap_mode='r'); Y = np.asarray(np.load(f'{C}/test_Y.npy'))
WC = np.load(f'{C}/test_WC.npy', mmap_mode='r')


class SiamUNet(nn.Module):
    def __init__(s, base=32, depth=5, ncls=3):
        super().__init__(); ch = [base * 2 ** i for i in range(depth)]
        s.enc = nn.ModuleList([Block(2 if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        s.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(4 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)) for c in ch])
        s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(depth - 1, 0, -1)])
        s.dec = nn.ModuleList([Block(ch[i - 1] * 2, ch[i - 1]) for i in range(depth - 1, 0, -1)])
        s.head = nn.Conv2d(ch[0], ncls, 1)

    def forward(s, x):
        e, p = x[:, :2], x[:, 2:4]; sk = []
        for i, (enc, fu) in enumerate(zip(s.enc, s.fuse)):
            if i:
                e, p = F.max_pool2d(e, 2), F.max_pool2d(p, 2)
            e, p = enc(e), enc(p); sk.append(fu(torch.cat([e, p, e - p, (e - p).abs()], 1)))
        y = sk.pop()
        for u, d in zip(s.up, s.dec):
            y = d(torch.cat([u(y), sk.pop()], 1))
        return s.head(y)


def cl(y): return np.where(y < 0, -1, np.clip(y, 0, 2)).astype(np.int8)


Yc = cl(Y)
IDX = np.where(np.load(f'{C}/test_ok.npy'))[0]; IDS = json.load(open(f'{C}/test_ids.json'))
HO = np.array([IDS[i] in set(l.strip() for l in open('dataset/ImpactMesh-Flood/split/impactmesh_flood_test_holdout.txt')) for i in IDX])
WCA = np.asarray(WC)


def iou(t): return float(t[0] / max(t.sum(), 1))


def run(arm, path_pat, nch):
    files = sorted(glob.glob(path_pat))
    out = {'base': {'test': [], 'holdout': []}, 'sup': {'test': [], 'holdout': []}}
    for f in files:
        if 'siam' in f:
            m = SiamUNet().to(DEV)
        else:
            m = UNet(nch, ncls=3).to(DEV)
        m.load_state_dict(torch.load(f, map_location=DEV)); m.eval()
        acc = {k: {'test': np.zeros(3), 'holdout': np.zeros(3)} for k in ('base', 'sup')}
        with torch.no_grad():
            for i in range(0, len(IDX), 16):
                b = IDX[i:i + 16]
                x = np.asarray(X[b], dtype=np.float32)
                if 'siam' in f or nch == 4:
                    raw = torch.from_numpy(np.concatenate([x[:, 2], x[:, 1]], 1)).to(DEV)
                else:
                    raw = torch.from_numpy(x[:, 2]).to(DEV)
                lo0 = m(prepg(raw)[0]).float().cpu().numpy()
                y = Yc[b]; v = (y >= 0); wc = WCA[b]
                for j in range(len(b)):
                    hh = 'holdout' if HO[i + j] else 'test'
                    for cond in ('base', 'sup'):
                        lo = lo0[j].copy()
                        if cond == 'sup':
                            lo[2][(wc[j] == 80) & v[j]] = -1e9
                        p = lo.argmax(0)
                        for split in ('test', 'holdout'):
                            if split == 'holdout' and hh != 'holdout':
                                continue
                            pk = (p == 2); tk = (y[j] == 2)
                            acc[cond][split] += np.array([int((pk & tk & v[j]).sum()), int((pk & ~tk & v[j]).sum()), int((~pk & tk & v[j]).sum())])
        for cond in ('base', 'sup'):
            for split in ('test', 'holdout'):
                out[cond][split].append(iou(acc[cond][split]))
        del m; torch.cuda.empty_cache()
    summ = {cond: {split: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), n=len(v), vals=[round(x, 4) for x in v])
                   for split, v in out[cond].items()} for cond in out}
    print(f'{arm:12s} n={len(files)}  test {summ["base"]["test"]["mean"]:.4f} -> {summ["sup"]["test"]["mean"]:.4f} '
          f'({summ["sup"]["test"]["mean"] - summ["base"]["test"]["mean"]:+.4f})   '
          f'hold {summ["base"]["holdout"]["mean"]:.4f} -> {summ["sup"]["holdout"]["mean"]:.4f} '
          f'({summ["sup"]["holdout"]["mean"] - summ["base"]["holdout"]["mean"]:+.4f})', flush=True)
    return summ


res = {}
res['event-only'] = run('event-only', 'models_im/c3_S2_n212_s*.pt', 2)
res['stacked'] = run('stacked', 'models_im/c3_S21_n212_s*.pt', 4)
res['bi-temporal'] = run('bi-temporal', 'models_im/c3siamrandom_S21_n212_s*.pt', 4)
json.dump(res, open('results_im3/sup_means.json', 'w'), indent=1)
print('saved results_im3/sup_means.json')
