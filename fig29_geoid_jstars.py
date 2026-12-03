"""Fig. 29b (v8, larger fonts): GEOID-Flood benchmark: pooled flood IoU per input arm on the test split and the held-out set."""
import json
import numpy as np
import matplotlib.pyplot as plt
from figstyle_jstars import C, W2, save
from armcolors import AC

R = 'results_geoid'; S = json.load(open(f'{R}/geoid_summary.json'))
runs = {i: [json.load(open(f'{R}/geoid_moco_{i}_n212_s{s}.json')) for s in range(3)] for i in ('ev', 'evwc', 'evpre', 'evprem', 'evrand')}
ARMS = [('ev', 'ev', ''), ('ev+sup', 'ev', '_sup'), ('evwc', 'evwc', ''), ('evrand', 'evrand', ''), ('evpre', 'evpre', ''),
        ('evpre+sup', 'evpre', '_sup'), ('evprem', 'evprem', ''), ('evprem+sup', 'evprem', '_sup')]
col = {'ev': AC['ev'], 'ev+sup': AC['sup'], 'evwc': AC['wc'], 'evrand': AC['wrong'], 'evpre': AC['pre'], 'evpre+sup': AC['pre'],
       'evprem': AC['prem'], 'evprem+sup': AC['prem']}
lab = {'ev': 'event\nonly', 'ev+sup': 'event\n+ sup.', 'evwc': 'WC\ncond.', 'evrand': 'wrong-loc.\nWC', 'evpre': 'pre-event', 'evpre+sup': 'pre-event\n+ sup.',
       'evprem': 'matched\npre-event', 'evprem+sup': 'matched\n+ sup.'}
fig, axs = plt.subplots(2, 1, figsize=(W2, 5.0), sharey=True)
rng = np.random.default_rng(0)
for ax, (split, ttl) in zip(axs, (('test', '(a) Test split (74 events, 38 also in training)'), ('heldout', '(b) Held-out set (unseen events)'))):
    for i, (a, inp, suf) in enumerate(ARMS):
        key = split + suf
        v = np.array([r[key]['flood'] for r in runs[inp]])
        ax.bar(i, v.mean(), 0.7, color=col[a], edgecolor='white' if not suf else '#222222', lw=0.5, hatch='////' if suf else None, zorder=2)
        ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=7, color='#222222', lw=0, zorder=3)
        n = S[split]['n_events']; imp = S[split][a].get('improved')
        ax.text(i, v.max() + 0.012, f'{v.mean():.3f}', ha='center', fontsize=8.6)
        if a != 'ev' and imp is not None:
            ax.text(i, v.max() + 0.052, f'{imp}/{n}', ha='center', fontsize=9.6, fontweight='bold', color='black', va='bottom', zorder=4)
    ax.set_xticks(range(len(ARMS))); ax.set_xticklabels([lab[a[0]] for a in ARMS], fontsize=8)
    ax.set_title(ttl + f', {S[split]["n_events"]} events', loc='left', fontsize=9.2); ax.grid(axis='x', visible=False)
    ax.set_ylim(0, 0.80)
[a.set_ylabel('pooled flood IoU (mean of 3 seeds)') for a in axs]
axs[0].text(0.01, 0.97, 'bold k/n: events improved vs. base arm (base = event only;\nfor +sup, the same model without suppression)', transform=axs[0].transAxes, fontsize=8, va='top', color='#333333')
fig.tight_layout(pad=0.3, w_pad=0.8)
save(fig, 'fig4')
for sp in ('test', 'heldout'):
    print(sp, S[sp]['n_events'], {a: (round(S[sp][a]['pooled'], 3), S[sp][a].get('improved')) for a, _, _ in ARMS})
