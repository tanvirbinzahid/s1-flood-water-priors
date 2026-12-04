"""Reviewer check (v14): sensitivity of the reliability count R to a tolerance. For each arm, events whose seed-mean flood-IoU
change against the base arm is >= +tau ("improved beyond tau") and < -tau ("worse beyond tau"), for tau = 0, 0.01, 0.024
(0.024 = mean per-seed retraining difference). tau = 0 with ">= 0" reproduces the paper's R (validation of this script).
Kuro Siwo 43-event CV (results_ks_cv) and GEOID-Flood test / held-out / strictly unseen test events (results_geoid).
Writes results_jstars/tol_check.json."""
import glob
import json
import os

import numpy as np

iou = lambda c: c[0] / max(sum(c), 1)
TAUS = (0.0, 0.01, 0.024)
OUT = {}


def counts(Mx, base, arms):
    o = {}
    for a in arms:
        d = Mx[a] - Mx[base[a]]
        o[a] = {f'{t}': dict(improved=int((d >= t).sum()) if t > 0 else int((d >= 0).sum()), worse=int((d < -t).sum())) for t in TAUS}
        o[a]['n'] = int(len(d))
    return o


# ---- Kuro Siwo CV: every event is a test event in exactly one fold; seeds 0-2
pe = {}
for inp in ('ev', 'evwc', 'evpre', 'evprem'):
    for f in glob.glob(f'results_ks_cv/ks_moco_{inp}_n212_s[0-2]_cv[0-4].json'):
        j = json.load(open(f))
        for e, d in j['per_event'].items():
            for arm, key in ((inp, 'base'), (inp + '+sup', 'sup')):
                if d.get(key) is not None:
                    pe.setdefault(e, {}).setdefault(arm, []).append(iou(d[key]['flood']))
            pe[e]['_tf'] = d['base']['flood'][0] + d['base']['flood'][2]
ARMS = ['ev+sup', 'evwc', 'evpre', 'evprem', 'evprem+sup']
ev_ = [e for e in pe if pe[e]['_tf'] > 0 and all(len(pe[e].get(a, [])) == 3 for a in ['ev'] + ARMS)]
Mx = {a: np.array([np.mean(pe[e][a]) for e in ev_]) for a in ['ev'] + ARMS}
OUT['ks_cv'] = counts(Mx, {'ev+sup': 'ev', 'evwc': 'ev', 'evpre': 'ev', 'evprem': 'ev', 'evprem+sup': 'evprem'}, ARMS)

# ---- GEOID-Flood (same event filter as summ_geoid.py: > 1000 flood pixels)
R = 'results_geoid'
runs = {inp: [json.load(open(f'{R}/geoid_moco_{inp}_n212_s{s}.json')) for s in range(3)] for inp in ('ev', 'evwc', 'evpre', 'evprem', 'evrand')}
GA = {'ev': ('ev', 'base'), 'ev+sup': ('ev', 'sup'), 'evwc': ('evwc', 'base'), 'evrand': ('evrand', 'base'), 'evpre': ('evpre', 'base'),
      'evpre+sup': ('evpre', 'sup'), 'evprem': ('evprem', 'base'), 'evprem+sup': ('evprem', 'sup')}
BASE = {a: 'evpre' if a == 'evpre+sup' else 'evprem' if a == 'evprem+sup' else 'ev' for a in GA if a != 'ev'}
unseen = set(json.load(open('results_jstars/geoid_unseen.json'))['unseen_events'])
for split, pek in (('test', 'per_event'), ('heldout', 'per_event_heldout')):
    pe = {}
    for a, (inp, key) in GA.items():
        for r in runs[inp]:
            for e, d in r[pek].items():
                if d.get(key) is not None:
                    pe.setdefault(e, {}).setdefault(a, []).append(iou(d[key]['flood']))
                    pe[e]['_tf'] = d['base']['flood'][0] + d['base']['flood'][2]
    ev_ = [e for e in pe if pe[e]['_tf'] > 1000 and all(len(pe[e].get(a, [])) == 3 for a in GA)]
    for name, evs in ((f'geoid_{split}', ev_),) + (((f'geoid_unseen', [e for e in ev_ if e in unseen]),) if split == 'test' else ()):
        Mx = {a: np.array([np.mean(pe[e][a]) for e in evs]) for a in GA}
        OUT[name] = counts(Mx, BASE, [a for a in GA if a != 'ev'])
json.dump(OUT, open('results_jstars/tol_check.json', 'w'), indent=1)
for k, v in OUT.items():
    print(f'== {k}')
    for a, r in v.items():
        print(f"  {a:11s} n={r['n']:3d}  " + '  '.join(f"tau={t}: +{r[t]['improved']}/-{r[t]['worse']}" for t in ('0.0', '0.01', '0.024')))
