"""Phase C analysis (pre-registered 2026-11-24 00:00): event-grouped 5-fold CV over all 43 Kuro Siwo events.
Inputs results_ks_cv/ks_moco_{ev,evwc,evpre,evprem}_n212_s{0,1,2}_cv{0..4}.json. Every event is a test event in exactly
one fold, so per-event IoU (seed mean) exists for all events. Arms: ev, ev+sup (WorldCover suppression on the ev model),
evwc, evpre, evprem (+ evprem+sup). Reports per fold pooled IoU, fold-macro, event-macro over all events with flood,
share improved, worst event, bootstrap CI over events; Spearman of the evpre gain with the |VV dry offset| per event.
Writes results_ks_cv/cv_summary.json."""
import json
import os

import numpy as np
from scipy import stats

R = 'results_ks_cv'; C = 'cache_ks/test_GRD'; rng = np.random.default_rng(0)
iou = lambda c: c[0] / max(sum(c), 1)
F = json.load(open(f'{C}/cv_folds.json'))['folds']
ARMS = {'ev': ('ev', 'base'), 'ev+sup': ('ev', 'sup'), 'evwc': ('evwc', 'base'), 'evpre': ('evpre', 'base'),
        'evprem': ('evprem', 'base'), 'evprem+sup': ('evprem', 'sup')}
res = {}                                                           # res[arm][fold][seed] = json
for f in range(5):
    for s in range(3):
        for inp in ('ev', 'evwc', 'evpre', 'evprem'):
            fn = f'{R}/ks_moco_{inp}_n212_s{s}_cv{f}.json'
            if os.path.exists(fn):
                res.setdefault(inp, {}).setdefault(f, {})[s] = json.load(open(fn))
OUT = {'per_fold': {}, 'events': {}}
# per fold pooled
for f in range(5):
    row = {}
    for a, (inp, key) in ARMS.items():
        v = [(r['test'] if key == 'base' else r['test_sup'])['flood'] for r in res[inp][f].values() if key == 'base' or r.get('test_sup')]
        row[a] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v))
    OUT['per_fold'][f] = row
# per event (seed mean IoU, flood class)
pe = {}
for f in range(5):
    for a, (inp, key) in ARMS.items():
        for s, r in res[inp][f].items():
            for e, d in r['per_event'].items():
                c = d.get(key)
                if c is None:
                    continue
                pe.setdefault(e, {}).setdefault(a, []).append(iou(c['flood']))
                tf = sum(c['flood'][::2]) if False else c['flood'][0] + c['flood'][2]
                pe[e].setdefault('_tf', tf)
                pe[e]['_fold'] = f
events = [e for e in pe if pe[e]['_tf'] > 0 and all(a in pe[e] for a in ARMS)]
M = {a: np.array([np.mean(pe[e][a]) for e in events]) for a in ARMS}
OUT['n_events_with_flood'] = len(events); OUT['n_events_total'] = len(pe)
OUT['event_macro'] = {a: float(M[a].mean()) for a in ARMS}
for a in ARMS:
    if a == 'ev':
        continue
    base = M['evprem'] if a == 'evprem+sup' else M['ev']
    d = M[a] - base
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    OUT.setdefault('vs_ev', {})[a] = dict(baseline='evprem' if a == 'evprem+sup' else 'ev', mean=float(d.mean()), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                         improved=int((d >= 0).sum()), worse_by_0_05=int((d < -0.05).sum()), worst=float(d.min()),
                                         worst_event=events[int(d.argmin())], p10=float(np.percentile(d, 10)), wilcoxon_p=float(stats.wilcoxon(d).pvalue))
OUT['n_events'] = len(events)
# fold-macro (fold 2 = event 1111009 alone)
for a in ARMS:
    OUT.setdefault('fold_macro', {})[a] = float(np.mean([OUT['per_fold'][f][a]['mean'] for f in range(5)]))
    OUT.setdefault('fold_macro_excl_f2', {})[a] = float(np.mean([OUT['per_fold'][f][a]['mean'] for f in (0, 1, 3, 4)]))
# dry offsets for all events (label-0 pixels, median VV/VH event - pre, up to 200 chips per event)
M2 = json.load(open(f'{C}/meta.json')); N = M2['N']; S = M2['samples']
X = np.memmap(f'{C}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224)); Y = np.memmap(f'{C}/Y.i8', np.int8, 'r', shape=(N, 224, 224))
evid = np.array([str(s['actid']) for s in S]); off = {}
for e in events:
    idx = np.sort(np.random.RandomState(0).permutation(np.where(evid == e)[0])[:200]); vals = [[], []]
    for c in range(0, len(idx), 64):
        j = idx[c:c + 64]; x = np.asarray(X[j], np.float32); y = np.asarray(Y[j]); m = y == 0
        for b in (0, 1):
            vals[b].append((x[:, 0, b] - x[:, 1, b])[m])
    off[e] = [float(np.median(np.concatenate(v))) if sum(len(a) for a in v) else float('nan') for v in vals]
d_pre = M['evpre'] - M['ev']; d_prem = M['evprem'] - M['ev']
ab = np.array([abs(off[e][0]) for e in events]); ok = np.isfinite(ab)
OUT['dry_offset'] = {e: off[e] for e in events}
OUT['spearman_absVV_vs_evpre_gain'] = dict(zip(('rho', 'p'), map(float, stats.spearmanr(ab[ok], d_pre[ok]))))
OUT['spearman_absVV_vs_evprem_gain'] = dict(zip(('rho', 'p'), map(float, stats.spearmanr(ab[ok], d_prem[ok]))))
big = ab > 3
OUT['events_offset_gt3dB'] = dict(n=int(big.sum()), events=[e for e, b in zip(events, big) if b],
                                  evpre_gain=float(d_pre[big].mean()) if big.any() else None, evprem_gain=float(d_prem[big].mean()) if big.any() else None)
json.dump(OUT, open(f'{R}/cv_summary.json', 'w'), indent=1)
print('events with flood', len(events), 'of', len(pe))
print('per fold pooled flood IoU (mean over 3 seeds):')
for f in range(5):
    print(' fold', f, ' '.join(f"{a}={OUT['per_fold'][f][a]['mean']:.3f}" for a in ARMS))
print('fold-macro', {a: round(v, 3) for a, v in OUT['fold_macro'].items()})
print('fold-macro excl. fold 2', {a: round(v, 3) for a, v in OUT['fold_macro_excl_f2'].items()})
print('event-macro', {a: round(v, 3) for a, v in OUT['event_macro'].items()})
for a, v in OUT['vs_ev'].items():
    print(f" {a:11s} vs {v['baseline']:6s} {v['mean']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] improved {v['improved']}/{len(events)} "
          f"worse>.05 {v['worse_by_0_05']} worst {v['worst']:+.3f} ({v['worst_event']}) p10 {v['p10']:+.3f} wilcoxon p {v['wilcoxon_p']:.4f}")
print('Spearman |VV dry offset| vs evpre gain', OUT['spearman_absVV_vs_evpre_gain'], '| vs evprem gain', OUT['spearman_absVV_vs_evprem_gain'])
print('events |offset|>3 dB', OUT['events_offset_gt3dB'])
