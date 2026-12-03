"""Phase C2 analysis (pre-registered 2026-11-25 02:10): GEOID-Flood v1.0, results_geoid/geoid_moco_{arm}_n212_s{0,1,2}.json.
For the test split (AoI-disjoint, shares events with train) and the held-out set (9 unseen events): pooled flood IoU
mean +- SD, paired change vs ev (t over seeds), event-macro IoU, events improved, worst event, bootstrap CI over events.
Suppression variants: ev+sup, evpre+sup, evprem+sup (WorldCover veto on the same model); soft/oracle on ev.
Writes results_geoid/geoid_summary.json."""
import json
import os

import numpy as np
from scipy import stats

R = 'results_geoid'; rng = np.random.default_rng(0)
iou = lambda c: c[0] / max(sum(c), 1)
runs = {inp: [json.load(open(f'{R}/geoid_moco_{inp}_n212_s{s}.json')) for s in range(3) if os.path.exists(f'{R}/geoid_moco_{inp}_n212_s{s}.json')]
        for inp in ('ev', 'evwc', 'evpre', 'evprem', 'evrand')}
ARMS = {'ev': ('ev', ''), 'ev+sup': ('ev', '_sup'), 'evwc': ('evwc', ''), 'evrand': ('evrand', ''), 'evpre': ('evpre', ''),
        'evpre+sup': ('evpre', '_sup'), 'evprem': ('evprem', ''), 'evprem+sup': ('evprem', '_sup')}
PEK = {'test': 'per_event', 'heldout': 'per_event_heldout'}
OUT = {}
for split in ('test', 'heldout'):
    o = OUT[split] = {}
    pooled = {a: [r[split + suf]['flood'] for r in runs[inp]] for a, (inp, suf) in ARMS.items()}
    for k in ('sup_soft1', 'sup_soft2', 'sup_soft4', 'sup_oracle'):
        ex = [r.get(split + '_extra') or {} for r in runs['ev']]
        if all(k in e for e in ex):
            pooled['ev+' + k] = [e[k]['flood'] for e in ex]
    pe = {}
    for a, (inp, suf) in ARMS.items():
        key = 'base' if suf == '' else 'sup'
        for r in runs[inp]:
            for e, d in r[PEK[split]].items():
                if d.get(key) is not None:
                    pe.setdefault(e, {}).setdefault(a, []).append(iou(d[key]['flood']))
                    pe[e]['_tf'] = d['base']['flood'][0] + d['base']['flood'][2]
    ev_ = [e for e in pe if pe[e]['_tf'] > 1000 and all(len(pe[e].get(a, [])) == 3 for a in ARMS)]
    Mx = {a: np.array([np.mean(pe[e][a]) for e in ev_]) for a in ARMS}
    o['n_events'] = len(ev_)
    for a, v in pooled.items():
        base = pooled['evpre'] if a == 'evpre+sup' else pooled['evprem'] if a == 'evprem+sup' else pooled['ev']
        d = np.array(v) - np.array(base)
        row = dict(pooled=float(np.mean(v)), sd=float(np.std(v, ddof=1)), d_pooled=float(d.mean()),
                   p=float(stats.ttest_1samp(d, 0).pvalue) if a not in ('ev',) and np.any(d) else None)
        if a in Mx:
            bm = Mx['evpre'] if a == 'evpre+sup' else Mx['evprem'] if a == 'evprem+sup' else Mx['ev']
            de = Mx[a] - bm
            bs = [de[rng.integers(0, len(de), len(de))].mean() for _ in range(10000)]
            row.update(macro=float(Mx[a].mean()), d_macro=float(de.mean()), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                       improved=int((de >= 0).sum()), worst=float(de.min()))
        o[a] = row
json.dump(OUT, open(f'{R}/geoid_summary.json', 'w'), indent=1)
for split in OUT:
    print(f"== {split}: {OUT[split]['n_events']} events with >1000 flood px")
    for a, r in OUT[split].items():
        if a == 'n_events':
            continue
        s = f"{a:16s} pooled {r['pooled']:.3f}+-{r['sd']:.3f} d {r['d_pooled']:+.3f}" + (f" p={r['p']:.3f}" if r['p'] is not None else '')
        if 'macro' in r:
            s += f" | macro {r['macro']:.3f} d {r['d_macro']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] improved {r['improved']}/{OUT[split]['n_events']} worst {r['worst']:+.3f}"
        print(s)
