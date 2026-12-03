"""Choose the radiometric-matching statistic for flood_ks.py --inp evprem on TRAINING events only (no test labels).

For each candidate, the pre-event band is shifted by stat(event) - stat(pre-event), computed per chip or per event
(event = all sampled chips of one flood event, i.e. a scene pair), with stat = median, 75th or 90th percentile.
Target after matching: dry pixels (label 0) show no change, and flooded pixels (label 2) keep their change relative
to dry pixels (flood_raw - dry_raw). Error per event and band = |dry_matched| + |flood_matched - (flood_raw - dry_raw)|.
Up to 200 random chips per event (seed 0). Writes results_ks/match_select.json."""
import json

import numpy as np

src = open('flood_ks.py', encoding='utf8').read(); ns = {}
exec(src[src.index('TRAIN_ACTS'):src.index('VAL_ACTS')], ns); TRAIN = ns['TRAIN_ACTS']
M = json.load(open('cache_ks/test_GRD/meta.json')); N = M['N']; ev = np.array([s['actid'] for s in M['samples']])
ok = np.array([s['valid_frac'] >= 0.5 for s in M['samples']])
X = np.memmap('cache_ks/test_GRD/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
Y = np.memmap('cache_ks/test_GRD/Y.i8', np.int8, 'r', shape=(N, 224, 224))
Q = {'median': 50, 'q75': 75, 'q90': 90}; rng = np.random.RandomState(0)
err = {f'{lvl}_{q}': [] for lvl in ('chip', 'event') for q in Q}; err['none'] = []; per_event = {}
for e in TRAIN:
    idx = np.where((ev == e) & ok)[0]
    if len(idx) == 0:
        continue
    idx = np.sort(rng.permutation(idx)[:200]); x = np.asarray(X[idx], np.float32); y = np.asarray(Y[idx])
    if not ((y == 2).any() and (y == 0).any()):
        continue
    E, P = x[:, 0], x[:, 1]                                                      # (n, 2, H, W) event, first pre-event
    shifts = {'none': np.zeros((len(idx), 2))}
    for q, pq in Q.items():
        shifts[f'chip_{q}'] = np.percentile(E.reshape(len(idx), 2, -1), pq, axis=2) - np.percentile(P.reshape(len(idx), 2, -1), pq, axis=2)
        ev_s = np.percentile(E.transpose(1, 0, 2, 3).reshape(2, -1), pq, axis=1) - np.percentile(P.transpose(1, 0, 2, 3).reshape(2, -1), pq, axis=1)
        shifts[f'event_{q}'] = np.broadcast_to(ev_s, (len(idx), 2))
    row = {}
    for nm, sh in shifts.items():
        e_b = []
        for b in range(2):
            d = E[:, b] - (P[:, b] + sh[:, b, None, None])
            dry, fl = np.median(d[y == 0]), np.median(d[y == 2])
            raw = E[:, b] - P[:, b]; target = np.median(raw[y == 2]) - np.median(raw[y == 0])
            e_b.append(abs(dry) + abs(fl - target))
        err[nm].append(float(np.mean(e_b))); row[nm] = float(np.mean(e_b))
    per_event[str(e)] = row
res = {k: float(np.mean(v)) for k, v in err.items()}
best = min((k for k in res if k != 'none'), key=res.get)
print(f'{len(per_event)} training events with dry and flood pixels')
for k in sorted(res, key=res.get):
    print(f'  {k:12s} mean error {res[k]:.2f} dB')
print('chosen:', best)
json.dump({'mean_error_db': res, 'chosen': best, 'per_event': per_event}, open('results_ks/match_select.json', 'w'), indent=1)
