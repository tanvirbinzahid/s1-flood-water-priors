"""Per-event radiometric shift for flood_ks.py --inp evprem (no labels used): for every Kuro Siwo event, per band,
shift = q75(event image) - q75(first pre-event image) over up to 200 random valid chips of the event (seed 0) -- the
estimator chosen on training events by match_select.py. Writes cache_ks/test_GRD/pre_shift_q75.json {actid: [VV, VH]}."""
import json

import numpy as np

M = json.load(open('cache_ks/test_GRD/meta.json')); N = M['N']; S = M['samples']
ev = np.array([s['actid'] for s in S]); ok = np.array([s['valid_frac'] >= 0.5 for s in S])
X = np.memmap('cache_ks/test_GRD/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
rng = np.random.RandomState(0); out = {}
for e in sorted(set(ev.tolist())):
    idx = np.where((ev == e) & ok)[0]
    if len(idx) == 0:
        idx = np.where(ev == e)[0]
    idx = np.sort(rng.permutation(idx)[:200]); x = np.asarray(X[idx], np.float32)
    E = x[:, 0].transpose(1, 0, 2, 3).reshape(2, -1); P = x[:, 1].transpose(1, 0, 2, 3).reshape(2, -1)
    out[str(int(e))] = [float(v) for v in np.percentile(E, 75, axis=1) - np.percentile(P, 75, axis=1)]
json.dump(out, open('cache_ks/test_GRD/pre_shift_q75.json', 'w'), indent=1)
for e in ('562', '1111002', '277', '1111013'):
    print(e, [round(v, 2) for v in out[e]])
print(len(out), 'events')
