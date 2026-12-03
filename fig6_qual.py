"""v10 Fig. 6 (new): side-by-side predictions of the five designs on five Kuro Siwo test chips chosen by fixed rules
(viz_predict.py -> results_jstars/viz_chips.npz). Columns: event VV, pre-event VV (raw), WorldCover water, label, then the
predictions of event-only, + WC suppression, + WC conditioning, + pre-event (raw), + pre-event (matched); each prediction panel
shows that chip's flood-water IoU. Output paper/figures_jstars/fig6.pdf/.png"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from figstyle_jstars import save, W2

D = np.load('results_jstars/viz_chips.npz')
LAB = ListedColormap(['#f2f2f2', '#2166ac', '#e66101', '#bdbdbd']); LN = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4)
ROW = {'A': 'suppression\nhelps most', 'C': 'conditioning\nhelps most', 'D': 'radiometric\nmismatch', 'B': 'suppression\nhurts most',
       'E': 'typical chip\n(median)'}
COLS = ['event VV', 'pre-event\nVV', 'WC water', 'label', 'event\nonly', 'WC\nsuppression', 'WC\nconditioning', 'pre-event\n(raw)', 'pre-event\n(matched)']
preds = ['p_ev', 'p_sup', 'p_wc', 'p_pre', 'p_prem']
n = len(D['rules'])
fig, axs = plt.subplots(n, 9, figsize=(W2, W2 * n / 9 * 1.12), gridspec_kw=dict(wspace=0.03, hspace=0.06))
for r in range(n):
    y = D['y'][r].astype(int); y[(y < 0) | (y > 3)] = 3
    panels = [('sar', D['ev_vv'][r]), ('sar', D['pre_vv'][r]), ('wc', (D['wc'][r] == 80).astype(int)), ('lab', y)] + [('lab', D[k][r]) for k in preds]
    for c, (kind, img) in enumerate(panels):
        a = axs[r, c]; a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color('#999999')
        if kind == 'sar': a.imshow(img, cmap='gray', vmin=-25, vmax=0, interpolation='nearest')
        elif kind == 'wc': a.imshow(img, cmap=ListedColormap(['#f2f2f2', '#0064c8']), vmin=0, vmax=1, interpolation='nearest')
        else: a.imshow(img, cmap=LAB, norm=LN, interpolation='nearest')
        if c >= 4:
            v = D['iou'][r, c - 4]
            a.text(0.04, 0.04, 'n/a' if not np.isfinite(v) else f'{v:.2f}', transform=a.transAxes, fontsize=8, ha='left', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
        if r == 0: a.set_title(COLS[c], fontsize=8, pad=3)
    lab = f"({chr(97 + r)}) {ROW[str(D['rules'][r])]}\nevent {int(D['event'][r])}"
    if str(D['rules'][r]) == 'D': lab += f"\nshift {D['shift'][r][0]:+.1f} dB"
    axs[r, 0].set_ylabel(lab, fontsize=8, rotation=0, ha='right', va='center', labelpad=4)
h = [Patch(color='#f2f2f2', label='dry'), Patch(color='#2166ac', label='permanent water'), Patch(color='#e66101', label='flood'),
     Patch(color='#bdbdbd', label='unlabelled'), Patch(color='#0064c8', label='WorldCover water')]
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 0.035), handlelength=1.2)
save(fig, 'fig6')
