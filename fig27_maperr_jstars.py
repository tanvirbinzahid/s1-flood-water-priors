# v8 variant of fig27_maperr.py: terminology (input conditioning / prediction-time suppression); output fig27b_maperr
"""Fig. 27: map-error sensitivity of WorldCover suppression on Kuro Siwo (7 seeds, 10 official test events)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from figstyle_jstars import C, W2, save
from armcolors import AC

res = json.load(open('results_ks/maperr.json')); seeds = sorted(res, key=int); evs = sorted({e for s in seeds for e in res[s]})
cnt = lambda s, e, v, k: np.array(res[s][e][v][k], float)
def pooled(v):
    out = []
    for s in seeds:
        c = sum(cnt(s, e, v, 'flood') for e in res[s]); out.append(c[0] / max(c.sum(), 1))
    return np.array(out)
base = pooled('base')
gain = lambda v: pooled(v) - base
def pct(v):
    d = np.array([[cnt(s, e, v, 'diag') for e in evs] for s in seeds])
    return float(100 * (d[..., 2].sum(1) / np.maximum(d[..., 0].sum(1), 1)).mean())
sd = lambda x: np.std(x, ddof=1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
sh = [0, 4, 8, 16, 32, 64]; vs = ['wc'] + [f'shift{k}' for k in sh[1:]]
g = [gain(v) for v in vs]; m = np.array([x.mean() for x in g]); e = np.array([sd(x) for x in g]); og = gain('oracle')
xs = np.arange(len(sh))
a1.axhline(0, color='#555555', ls='--', lw=0.8)
a1.axhline(og.mean(), color=AC['sup'], ls=':', lw=1.1)
a1.text(len(sh) - 0.55, og.mean(), 'oracle suppression', color=AC['sup'], fontsize=8, va='bottom', ha='right')
rng = np.random.default_rng(0)
for i, x in enumerate(g):
    a1.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=5, color='#444444', alpha=.5, lw=0, zorder=3)
a1.errorbar(xs, m, e, color=AC['sup'], marker='o', ms=4, lw=1.2, capsize=2.5, zorder=4, label='WC suppression (map shifted)')
a1.set_xticks(xs); a1.set_xticklabels([f'{s}\n({s*10})' for s in sh])
a1.set_xlabel('map translation, px (m)'); a1.set_ylabel(r'$\Delta$ pooled flood IoU vs. no suppression')
a1.set_title('(a) Shifted WorldCover map', loc='left'); a1.grid(axis='x', visible=False)
a1.legend(frameon=False, loc='lower left', fontsize=8)

L = {'wc': 'WorldCover (as is)', 'premask': 'pre-event premask', 'oracle': 'oracle permanent water'}
for k in (1, 2, 4): L[f'erode{k}'] = f'erode {k} px'; L[f'dilate{k}'] = f'dilate {k} px'
for k in (10, 25, 50): L[f'drop{k}'] = f'drop {k}% of water bodies'
rows = sorted(((gain(v).mean(), sd(gain(v)), v) for v in L), key=lambda r: r[0])
col = lambda v: AC['pre'] if v == 'premask' else AC['sup'] if v in ('wc', 'oracle') else AC['wrong']
ys = np.arange(len(rows))
a2.barh(ys, [r[0] for r in rows], xerr=[r[1] for r in rows], color=[col(r[2]) for r in rows], edgecolor='#777777', lw=0.4,
        error_kw=dict(lw=0.7, capsize=1.5), height=0.7, zorder=2)
xmax = max(r[0] + r[1] for r in rows); xmin = min(r[0] - r[1] for r in rows)
for y, r in zip(ys, rows):
    a2.text(max(r[0] + r[1], 0) + 0.006, y, f'{pct(r[2]):.1f}%', va='center', fontsize=8)   # clear of the error-bar cap
a2.axvline(0, color='#555555', ls='--', lw=0.8)
a2.set_yticks(ys); a2.set_yticklabels([L[r[2]] for r in rows]); a2.set_xlim(min(xmin, 0) - 0.005, xmax + 0.04)
a2.set_xlabel(r'$\Delta$ pooled flood IoU vs. no suppression'); a2.grid(axis='y', visible=False)
a2.set_title('(b) Map perturbations (label: % true flood removed)', loc='left')
fig.tight_layout(pad=0.3, w_pad=1.0)
save(fig, 'fig3')
print({v: round(gain(v).mean(), 4) for v in L}); print({v: round(pct(v), 2) for v in L})
print('shift', m.round(4), e.round(4), 'oracle', og.mean())
