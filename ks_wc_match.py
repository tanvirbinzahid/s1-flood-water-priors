"""Water-fraction-matched wrong-location map for arm evrandm: for every Kuro Siwo chip, the chip from a DIFFERENT event
whose WorldCover water fraction (class 80) is closest (ties broken by a seeded random order). Writes
cache_ks/test_GRD/wc_match.npy (int32 index per chip) and prints how well fractions match."""
import json

import numpy as np

C = 'cache_ks/test_GRD'
M = json.load(open(f'{C}/meta.json')); N = M['N']; S = M['samples']
W = np.memmap(f'{C}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
ev = np.array([s['actid'] for s in S])
fr = np.concatenate([(np.asarray(W[i:i + 2000]) == 80).mean((1, 2)) for i in range(0, N, 2000)])
rng = np.random.RandomState(5); order = rng.permutation(N)                # random tie-break
o = order[np.argsort(fr[order], kind='stable')]; fs = fr[o]; out = np.empty(N, np.int32)
for i in range(N):
    p = np.searchsorted(fs, fr[i]); lo, hi = p - 1, p
    cand = []
    while len(cand) < 1:                                                   # walk outwards to the nearest other-event chip
        dl = fr[i] - fs[lo] if lo >= 0 else np.inf; dh = fs[hi] - fr[i] if hi < N else np.inf
        if dl <= dh:
            j = o[lo]; lo -= 1
        else:
            j = o[hi]; hi += 1
        if ev[j] != ev[i]:
            cand.append(j)
    out[i] = cand[0]
np.save(f'{C}/wc_match.npy', out)
d = np.abs(fr - fr[out]); print('N', N, 'mean |frac diff|', d.mean(), 'max', d.max(), 'same event', int((ev == ev[out]).sum()),
                               'self', int((out == np.arange(N)).sum()), 'chips with water', int((fr > 0).sum()))
