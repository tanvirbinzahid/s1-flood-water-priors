"""Choose a label-free pre-event water-mask rule on TRAINING events only (Kuro Siwo), for arm evpm / pre-mask suppression.
Mask = (smoothed radiometrically matched pre-event band < t). Candidates: band VV | VH | both, box kernel 1/3/5/7,
threshold grid. Criterion: IoU with the permanent-water label (class 1) on labelled pixels of up to 1500 training chips.
Writes cache_ks/test_GRD/pre_mask_rule.json; also reports WorldCover's IoU on the same chips for reference."""
import json

import numpy as np
from scipy.ndimage import uniform_filter

C = 'cache_ks/test_GRD'
src = open('flood_ks.py', encoding='utf8').read(); ns = {}
exec(src[src.index('TRAIN_ACTS'):src.index('ap = argparse')], ns)
M = json.load(open(f'{C}/meta.json')); N = M['N']; S = M['samples']
X = np.memmap(f'{C}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
Y = np.memmap(f'{C}/Y.i8', np.int8, 'r', shape=(N, 224, 224)); W = np.memmap(f'{C}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
SH = json.load(open(f'{C}/pre_shift_q75.json'))
ev = np.array([s['actid'] for s in S]); ok = np.array([s['valid_frac'] >= 0.5 for s in S])
pool = np.where(ok & np.isin(ev, ns['TRAIN_ACTS']))[0]
idx = np.sort(np.random.RandomState(11).permutation(pool)[:1500])
T = np.arange(-30, -9.5, 0.5); K = (1, 3, 5, 7)
acc = {(b, k): np.zeros((len(T), 3)) for b in ('VV', 'VH', 'both') for k in K}; wcc = np.zeros(3)
for c in range(0, len(idx), 100):
    j = idx[c:c + 100]; x = np.asarray(X[j], np.float32)[:, 1]; y = np.asarray(Y[j]); w = np.asarray(W[j]) == 80
    x = x + np.array([SH[str(int(ev[i]))] for i in j], np.float32)[:, :, None, None]
    v = (y >= 0) & (y != 3); t = (y == 1) & v
    wcc += [(w & t).sum(), (w & v & ~t).sum(), (~w & t).sum()]
    for k in K:
        sm = x if k == 1 else uniform_filter(x, size=(1, 1, k, k), mode='nearest')
        for i, th in enumerate(T):
            for b, m in (('VV', sm[:, 0] < th), ('VH', sm[:, 1] < th - 7), ('both', (sm[:, 0] < th) & (sm[:, 1] < th - 7))):
                acc[(b, k)][i] += [(m & t).sum(), (m & v & ~t).sum(), (~m & t).sum()]
best = max(((acc[key][i, 0] / acc[key][i].sum(), key, T[i]) for key in acc for i in range(len(T))))
iou, (band, k), th = best
c = acc[(band, k)][list(T).index(th)]
rule = dict(band=band, kernel=int(k), vv_thr=float(th), vh_thr=float(th - 7), train_iou=float(iou),
            precision=float(c[0] / (c[0] + c[1])), recall=float(c[0] / (c[0] + c[2])), n_chips=int(len(idx)),
            worldcover_iou_same_chips=float(wcc[0] / wcc.sum()), note='VH threshold = VV threshold - 7 dB (fixed offset)')
json.dump(rule, open(f'{C}/pre_mask_rule.json', 'w'), indent=1); print(rule)
for b in ('VV', 'VH', 'both'):
    print(b, {k: round(max(acc[(b, k)][:, 0] / acc[(b, k)].sum(1)), 3) for k in K})
