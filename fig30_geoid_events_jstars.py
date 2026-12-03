"""Fig. 30: GEOID-Flood per-event change in flood-water IoU against event-only (seed means, 3 seeds): test split (74 events) and held-out set (9 events).
Event selection and seed-averaging identical to summ_geoid.py (events with >1000 flood pixels, all arms present for all 3 seeds)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from figstyle_jstars import C, W2, save
from armcolors import AC

R = 'results_geoid'; iou = lambda c: c[0] / max(sum(c), 1)
runs = {i: [json.load(open(f'{R}/geoid_moco_{i}_n212_s{s}.json')) for s in range(3)] for i in ('ev', 'evwc', 'evpre', 'evprem')}
ARMS = {'ev': ('ev', 'base'), 'ev+sup': ('ev', 'sup'), 'evwc': ('evwc', 'base'), 'evpre': ('evpre', 'base'), 'evprem': ('evprem', 'base')}
cols = {'ev+sup': AC['sup'], 'evwc': AC['wc'], 'evpre': AC['pre'], 'evprem': AC['prem']}
names = {'ev+sup': 'WC\nsuppr.', 'evwc': 'WC\ncond.', 'evpre': 'pre-\nevent', 'evprem': 'matched\npre-event'}
PEK = {'test': 'per_event', 'heldout': 'per_event_heldout'}
S = json.load(open(f'{R}/geoid_summary.json'))
rng = np.random.default_rng(1)
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.1), gridspec_kw=dict(width_ratios=[1.15, 1]))
out = {}
for ax, split, ttl in zip(axs, ('test', 'heldout'), ('(a) Test split, 74 events (38 also in training)', '(b) Held-out, 9 unseen events')):
    pe = {}
    for a, (inp, k) in ARMS.items():
        for r in runs[inp]:
            for e, d in r[PEK[split]].items():
                if d.get(k) is not None:
                    pe.setdefault(e, {}).setdefault(a, []).append(iou(d[k]['flood'])); pe[e]['_tf'] = d['base']['flood'][0] + d['base']['flood'][2]
    ev_ = [e for e in pe if pe[e]['_tf'] > 1000 and all(len(pe[e].get(a, [])) == 3 for a in ARMS)]
    assert len(ev_) == S[split]['n_events'], (len(ev_), split)
    M = {a: np.array([np.mean(pe[e][a]) for e in ev_]) for a in ARMS}
    D = {a: M[a] - M['ev'] for a in ARMS if a != 'ev'}
    ax.axhline(0, color='#555555', lw=0.8)
    lo_all = min(d.min() for d in D.values()); hi_all = max(d.max() for d in D.values())
    for i, a in enumerate(D):
        d = D[a]; x = i + rng.uniform(-.22, .22, len(d))
        ax.scatter(x, d, s=7 if split == 'test' else 14, color=cols[a], alpha=.75, lw=0, zorder=3)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.errorbar(i + .36, d.mean(), [[d.mean() - lo], [hi - d.mean()]], color=C['ink'], marker='s', ms=4.2, lw=1.3, capsize=2.5, zorder=5)
        ax.text(i, hi_all + 0.02, f'{int((d >= 0).sum())}/{len(d)}\n{d.min():+.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        out.setdefault(split, {})[a] = dict(mean=float(d.mean()), improved=int((d >= 0).sum()), n=len(d), worst=float(d.min()), ci=[float(lo), float(hi)])
    ax.set_xticks(range(4)); ax.set_xticklabels([names[a] for a in D], fontsize=8); ax.set_xlim(-.5, 3.65)
    ax.set_ylim(lo_all - 0.03, hi_all + 0.14); ax.grid(axis='x', visible=False)
    ax.set_title(ttl, loc='left', fontsize=8)
axs[0].set_ylabel(r'$\Delta$ flood IoU vs. event only')
fig.tight_layout(pad=0.3, w_pad=1.0)
save(fig, 'fig5')
for s_, v in out.items():
    for a, r in v.items():
        print(s_, a, round(r['mean'], 3), f"{r['improved']}/{r['n']}", round(r['worst'], 3), [round(x, 3) for x in r['ci']])
