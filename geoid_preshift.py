"""Per-event radiometric shift for flood_geoid.py --inp evprem (no labels used): for every GEOID-Flood event (chips of all
splits pooled, since events span splits), per band, shift = q75(event post image) - q75(pre image) over valid pixels
(nodata = -30 excluded) of up to 200 random chips (valid_frac>=0.5, else all chips) of the event (seed 0); mirrors
ks_preshift.py. Writes cache_geoid/pre_shift_q75.json {event_id: [VV, VH]}."""
import json

import numpy as np

NODATA = -30.0 + 1e-3; D = {}
for split in ('train', 'val', 'test', 'heldout'):
    M = json.load(open(f'cache_geoid/{split}/meta.json'))
    D[split] = (M['N'], np.array([s['event_id'] for s in M['samples']]), np.array([s['valid_frac'] >= 0.5 for s in M['samples']]),
                np.memmap(f'cache_geoid/{split}/X.f16', np.float16, 'r', shape=(M['N'], 2, 2, 224, 224)))
rng = np.random.RandomState(0); out = {}
for e in sorted(set().union(*[set(d[1].tolist()) for d in D.values()])):
    refs = [(sp, i) for sp, d in D.items() for i in np.where((d[1] == e) & d[2])[0]]
    if not refs:
        refs = [(sp, i) for sp, d in D.items() for i in np.where(d[1] == e)[0]]
    sel = [refs[j] for j in sorted(rng.permutation(len(refs))[:200])]
    x = np.stack([np.asarray(D[sp][3][i], np.float32) for sp, i in sel])
    sh = []
    for b in range(2):
        E = x[:, 0, b].ravel(); P = x[:, 1, b].ravel()
        E = E[E > NODATA]; P = P[P > NODATA]
        sh.append(float(np.percentile(E, 75) - np.percentile(P, 75)) if len(E) and len(P) else 0.0)
    out[e] = sh
json.dump(out, open('cache_geoid/pre_shift_q75.json', 'w'), indent=1)
for e in list(out)[:6]:
    print(e, [round(v, 2) for v in out[e]])
print(len(out), 'events')
