"""G2d: TerraMind-base vs MoCo ResNet-50 U-Net on Kuro Siwo (212 labels, 7 seeds, official test events).

Seed level: paired t over seeds. Event level: per-event flood IoU averaged over seeds, bootstrap CI + Wilcoxon over the
10 test events. Writes results_tm/tm_summary.json.
"""
import json

import numpy as np
from scipy import stats

iou = lambda c: c[0] / max(sum(c), 1)
L = lambda pat: {s: json.load(open(pat.format(s=s))) for s in range(7)}
TM = {i: L(f'results_tm/tm_tmbase_{i}_n212_s{{s}}.json') for i in ('ev', 'evpre')}
RN = {i: L(f'results_ks/ks_moco_{i}_n212_s{{s}}.json') for i in ('ev', 'evpre', 'evwc')}
events = sorted(TM['ev'][0]['per_event'], key=int); rng = np.random.default_rng(0); out = {}


def arm(D, key):
    return {s: D[s]['test' if key == 'base' else 'test_sup']['flood'] for s in D}


def ev_arm(D, key):
    return np.array([np.mean([iou(D[s]['per_event'][e][key]['flood']) for s in D]) for e in events])


rows = {'TerraMind event-only': (TM['ev'], 'base'), 'TerraMind + WC suppression': (TM['ev'], 'sup'),
        'TerraMind + pre-event': (TM['evpre'], 'base'), 'TerraMind + pre-event + WC sup': (TM['evpre'], 'sup'),
        'ResNet-50 event-only': (RN['ev'], 'base'), 'ResNet-50 + WC suppression': (RN['ev'], 'sup'),
        'ResNet-50 + WC channel': (RN['evwc'], 'base'), 'ResNet-50 + pre-event': (RN['evpre'], 'base')}
print(f'{"arm":32s} flood   perm    water')
for n, (D, k) in rows.items():
    t = [D[s]['test' if k == 'base' else 'test_sup'] for s in D]
    out[n] = dict(flood=np.mean([x['flood'] for x in t]), perm=np.mean([x['perm'] for x in t]), water=np.mean([x['water'] for x in t]),
                  per_seed=[x['flood'] for x in t])
    print(f'{n:32s} {out[n]["flood"]:.4f}  {out[n]["perm"]:.4f}  {out[n]["water"]:.4f}')


def contrast(name, A, B, eA, eB):
    d = np.array([A[s] - B[s] for s in range(7)]); de = eA - eB
    bs = [rng.choice(de, len(de)).mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    out['C: ' + name] = dict(d=d.mean(), pos=int((d > 0).sum()), p=stats.ttest_1samp(d, 0).pvalue, d_ev=de.mean(), ci=[lo, hi],
                             pos_ev=int((de > 0).sum()), p_w=stats.wilcoxon(de).pvalue)
    c = out['C: ' + name]
    print(f'  {name:44s} seed {c["d"]:+.4f} ({c["pos"]}/7, p={c["p"]:.4f})  event {c["d_ev"]:+.4f} [{lo:+.3f},{hi:+.3f}] '
          f'{c["pos_ev"]}/10 W p={c["p_w"]:.3f}')


print('\ncontrasts')
contrast('TM WC suppression - TM event-only', arm(TM['ev'], 'sup'), arm(TM['ev'], 'base'), ev_arm(TM['ev'], 'sup'), ev_arm(TM['ev'], 'base'))
contrast('TM pre-event - TM event-only', arm(TM['evpre'], 'base'), arm(TM['ev'], 'base'), ev_arm(TM['evpre'], 'base'), ev_arm(TM['ev'], 'base'))
contrast('TM pre-event+sup - TM pre-event', arm(TM['evpre'], 'sup'), arm(TM['evpre'], 'base'), ev_arm(TM['evpre'], 'sup'), ev_arm(TM['evpre'], 'base'))
contrast('TM event-only - R50 event-only', arm(TM['ev'], 'base'), arm(RN['ev'], 'base'), ev_arm(TM['ev'], 'base'), ev_arm(RN['ev'], 'base'))
contrast('TM pre-event - R50 pre-event', arm(TM['evpre'], 'base'), arm(RN['evpre'], 'base'), ev_arm(TM['evpre'], 'base'), ev_arm(RN['evpre'], 'base'))
contrast('TM + WC sup - R50 + WC sup', arm(TM['ev'], 'sup'), arm(RN['ev'], 'sup'), ev_arm(TM['ev'], 'sup'), ev_arm(RN['ev'], 'sup'))
print('\nper-event flood IoU (mean over seeds): event | TM ev | TM sup | TM pre | R50 ev | R50 pre')
for i, e in enumerate(events):
    print(f'  {e:>8s} ' + ' '.join(f'{v[i]:.3f}' for v in (ev_arm(TM['ev'], 'base'), ev_arm(TM['ev'], 'sup'), ev_arm(TM['evpre'], 'base'),
                                                        ev_arm(RN['ev'], 'base'), ev_arm(RN['evpre'], 'base'))))
json.dump(out, open('results_tm/tm_summary.json', 'w'), indent=1, default=float)
