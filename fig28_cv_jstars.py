# v8 variant of fig28_cv.py: terminology (input conditioning / prediction-time suppression); output fig28b_cv
"""Fig. 28: 43-event, event-grouped 5-fold CV on Kuro Siwo: per-event flood-IoU change vs event-only."""
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from figstyle_jstars import C, W2, save
from armcolors import AC

R = 'results_ks_cv'; S = json.load(open(f'{R}/cv_summary.json'))
iou = lambda c: c[0] / max(sum(c), 1)
ARMS = {'ev': ('ev', 'base'), 'ev+sup': ('ev', 'sup'), 'evwc': ('evwc', 'base'), 'evpre': ('evpre', 'base'), 'evprem': ('evprem', 'base')}
pe = {}
for f in range(5):
    for s in range(3):
        for inp in ('ev', 'evwc', 'evpre', 'evprem'):
            r = json.load(open(f'{R}/ks_moco_{inp}_n212_s{s}_cv{f}.json'))
            for e, d in r['per_event'].items():
                for a, (i2, k) in ARMS.items():
                    if i2 == inp and d.get(k) is not None:
                        pe.setdefault(e, {}).setdefault(a, []).append(iou(d[k]['flood']))
events = [e for e in S['dry_offset'] if all(len(pe[e].get(a, [])) == 3 for a in ARMS)]
assert len(events) == 43, len(events)
M = {a: np.array([np.mean(pe[e][a]) for e in events]) for a in ARMS}
D = {a: M[a] - M['ev'] for a in ARMS if a != 'ev'}
big = np.array([e in S['events_offset_gt3dB']['events'] for e in events])
off = np.array([abs(S['dry_offset'][e][0]) for e in events])
cols = {'ev+sup': AC['sup'], 'evwc': AC['wc'], 'evpre': AC['pre'], 'evprem': AC['prem']}
names = {'ev+sup': 'event +\nWC suppression', 'evwc': 'event +\nWC conditioning', 'evpre': 'event +\npre-event', 'evprem': 'event +\nmatched pre-event'}
rng = np.random.default_rng(1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 3.3), gridspec_kw=dict(width_ratios=[2.0, 1]))
a1.axhline(0, color='#555555', lw=0.8)
for i, a in enumerate(D):
    d = D[a]; x = i + rng.uniform(-.2, .2, len(d))
    a1.scatter(x[~big], d[~big], s=13, color=cols[a], alpha=.75, lw=0, zorder=3)
    a1.scatter(x[big], d[big], s=26, marker='D', facecolor='none', edgecolor=cols[a], lw=1.0, zorder=4)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    a1.errorbar(i + .36, d.mean(), [[d.mean() - lo], [hi - d.mean()]], color=C['ink'], marker='s', ms=4.5, lw=1.4, capsize=3, zorder=5)
    a1.text(i, 0.80, f'improved {int((d >= 0).sum())}/43\nmean {d.mean():+.3f}', ha='center', va='top', fontsize=8)
a1.scatter([], [], s=13, color='#777777', label='event (seed mean)')
a1.scatter([], [], s=26, marker='D', facecolor='none', edgecolor='#444444', label=r'$|\mathrm{VV\ dry\ offset}|>3$ dB (5 events)')
a1.errorbar([], [], [], color=C['ink'], marker='s', ms=4.5, label='mean, 95% bootstrap CI')
a1.set_xticks(range(4)); a1.set_xticklabels([names[a] for a in D]); a1.set_xlim(-.5, 3.65); a1.set_ylim(-0.62, 0.82)
a1.set_ylabel(r'$\Delta$ flood IoU vs. event only'); a1.grid(axis='x', visible=False)
a1.legend(frameon=False, loc='lower left', fontsize=8, ncol=1, borderaxespad=0.1)
a1.set_title('(a) 43 Kuro Siwo events, 5-fold event-grouped CV', loc='left')

d = D['evpre']; rho, p = stats.spearmanr(off, d)
a2.axhline(0, color='#555555', lw=0.8)
a2.scatter(off[~big], d[~big], s=13, color=AC['pre'], alpha=.75, lw=0, label=rf'$\rho$ = {rho:+.2f} (p = {p:.2g})')
a2.scatter(off[big], d[big], s=26, marker='D', facecolor='none', edgecolor=AC['pre'], lw=1.0)
a2.axvline(3, color='#999999', ls=':', lw=0.8)
a2.set_xlabel(r'$|$VV dry offset$|$ (dB)'); a2.set_ylabel(r'$\Delta$ flood IoU, event + pre-event')
a2.legend(frameon=False, loc='upper right', fontsize=8, handletextpad=0.1)
a2.set_title('(b) Pre-event gain vs. offset', loc='left')
fig.tight_layout(pad=0.3, w_pad=1.0)
save(fig, 'fig2')
print({a: (round(D[a].mean(), 3), int((D[a] >= 0).sum())) for a in D}, 'rho', rho, p, 'big', big.sum(), D['evpre'][big].round(3))
