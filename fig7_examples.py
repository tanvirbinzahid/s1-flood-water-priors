"""v10 Fig. 7 (new): what the controls and the two anomalies look like in the data. Three rows, chips chosen by stated rules:
 (a) location control, Kuro Siwo official test events: among chips with >=5% flood, valid_frac>=0.95 and WorldCover-water vs
     labelled-permanent-water IoU >= 0.6, the chip whose permanent-water share is most balanced (max of min(p, 1-p)). Panels: event VV, label, WorldCover water, WorldCover water rolled 32 px (320 m)
     = the translated-map control, outline of the labelled permanent water on the map panels.
 (b) event 1111009 (Kuro Siwo CV fold 2): chip with the largest flood fraction (valid_frac >= 0.99). Panels: event VV, pre-event VV,
     label, WorldCover land cover (ESA palette) - flood over cropland, little mapped water.
 (c) GEOID-Flood EMSR273 (test split): among chips with >=90% labelled pixels, the chip most balanced between permanent water and dry. Panels: post VV, pre VV, label,
     WorldCover water - permanent water bright in the pre-event image.
Output paper/figures_jstars/fig7.pdf/.png"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from figstyle_jstars import save, W1

LAB = ListedColormap(['#f2f2f2', '#2166ac', '#e66101', '#bdbdbd']); LN = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4)
WCP = {10: '#006400', 20: '#ffbb22', 30: '#ffff4c', 40: '#f096ff', 50: '#fa0000', 60: '#b4b4b4', 70: '#f0f0f0', 80: '#0064c8',
       90: '#0096a0', 95: '#00cf75', 100: '#fae6a0', 0: '#ffffff'}
WCN = {10: 'tree', 20: 'shrub', 30: 'grass', 40: 'cropland', 50: 'built-up', 60: 'bare', 80: 'water', 90: 'wetland'}


def ks():
    C = 'cache_ks/test_GRD'; M = json.load(open(f'{C}/meta.json')); N = M['N']; S = M['samples']
    X = np.memmap(f'{C}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224)); Y = np.memmap(f'{C}/Y.i8', np.int8, 'r', shape=(N, 224, 224))
    W = np.memmap(f'{C}/WC.u8', np.uint8, 'r', shape=(N, 224, 224)); return S, X, Y, W


def frac(y, k):
    v = (y >= 0) & (y != 3); return ((y == k) & v).sum() / max(v.sum(), 1)


S, X, Y, W = ks(); ev = np.array([s['actid'] for s in S])
TEST = [321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013]
def bal_iou(y, w):          # balance of permanent water vs other labelled land, and WorldCover/label agreement
    v = (y >= 0) & (y != 3); pm = (y == 1) & v; pf = pm.sum() / max(v.sum(), 1)
    iou = (pm & w).sum() / max((pm | (w & v)).sum(), 1); return min(pf, 1 - pf), iou
best, ia = -1, None
for k in np.where(np.isin(ev, TEST))[0]:
    y = np.asarray(Y[k]); w = np.asarray(W[k]) == 80
    if frac(y, 2) >= .05 and S[k]['valid_frac'] >= .95:
        b, iou = bal_iou(y, w)
        if iou >= .6 and b > best: best, ia = b, k
cand = [k for k in np.where(ev == 1111009)[0] if S[k]['valid_frac'] >= .99]
ib = max(cand, key=lambda k: S[k].get('pflood', 0))
G = 'cache_geoid/test'; GM = json.load(open(f'{G}/meta.json')); GN = GM['N']
GX = np.memmap(f'{G}/X.f16', np.float16, 'r', shape=(GN, 2, 2, 224, 224)); GY = np.memmap(f'{G}/Y.i8', np.int8, 'r', shape=(GN, 224, 224))
GW = np.memmap(f'{G}/WC.u8', np.uint8, 'r', shape=(GN, 224, 224))
gc = [i for i, s in enumerate(GM['samples']) if s['event_id'] == 'EMSR273']
ic = max(gc, key=lambda i: min(frac(np.asarray(GY[i]), 1), frac(np.asarray(GY[i]), 0)) if (np.asarray(GY[i]) != 3).mean() >= .9 else -1)
print('chips', ia, ev[ia], ib, ic, GM['samples'][ic]['tile'])

sar = dict(cmap='gray', vmin=-25, vmax=0)
fig, axs = plt.subplots(3, 4, figsize=(W1, W1 * 0.98), gridspec_kw=dict(wspace=0.05, hspace=0.30))
for a in axs.flat: a.set_xticks([]); a.set_yticks([]); a.grid(False)


def outline(a, y):
    a.contour((np.asarray(y) == 1).astype(float), levels=[.5], colors='#ffd400', linewidths=0.7)


x = np.asarray(X[ia], np.float32); y = np.asarray(Y[ia]); w = np.asarray(W[ia]) == 80
axs[0, 0].imshow(x[0, 0], **sar); axs[0, 1].imshow(y, cmap=LAB, norm=LN, interpolation='nearest')
axs[0, 2].imshow(np.where(w, 1, 0), cmap=ListedColormap(['#f2f2f2', '#0064c8']), vmin=0, vmax=1); outline(axs[0, 2], y)
axs[0, 3].imshow(np.where(np.roll(w, (32, 32), axis=(0, 1)), 1, 0), cmap=ListedColormap(['#f2f2f2', '#0064c8']), vmin=0, vmax=1); outline(axs[0, 3], y)
for a, t in zip(axs[0], ('event VV', 'label', 'WC water', 'WC shifted\n320 m')): a.set_title(t, fontsize=8)
axs[0, 0].set_ylabel(f'(a) KS {ev[ia]}', fontsize=8)

x = np.asarray(X[ib], np.float32); y = np.asarray(Y[ib]); wc = np.asarray(W[ib])
axs[1, 0].imshow(x[0, 0], **sar); axs[1, 1].imshow(x[1, 0], **sar); axs[1, 2].imshow(y, cmap=LAB, norm=LN, interpolation='nearest')
cls = sorted(set(np.unique(wc).tolist()) | {80}); rgb = np.zeros(wc.shape + (3,))
for c in cls: rgb[wc == c] = matplotlib_rgb = [int(WCP.get(c, '#ffffff')[i:i + 2], 16) / 255 for i in (1, 3, 5)]
axs[1, 3].imshow(rgb)
for a, t in zip(axs[1], ('event VV', 'pre VV', 'label', 'WC classes')): a.set_title(t, fontsize=8)
axs[1, 0].set_ylabel('(b) KS 1111009', fontsize=8)
present = [c for c in np.unique(wc).tolist() if c in WCN and (wc == c).mean() > 0.01]

x = np.asarray(GX[ic], np.float32); y = np.asarray(GY[ic]); w = np.asarray(GW[ic]) == 80
axs[2, 0].imshow(x[0, 0], **sar); axs[2, 1].imshow(x[1, 0], **sar); axs[2, 2].imshow(y, cmap=LAB, norm=LN, interpolation='nearest')
axs[2, 3].imshow(np.where(w, 1, 0), cmap=ListedColormap(['#f2f2f2', '#0064c8']), vmin=0, vmax=1); outline(axs[2, 3], y)
for a, t in zip(axs[2], ('event VV', 'pre VV', 'label', 'WC water')): a.set_title(t, fontsize=8)
axs[2, 0].set_ylabel('(c) GEOID EMSR273', fontsize=8)

h = [Patch(color='#f2f2f2', label='dry'), Patch(color='#2166ac', label='permanent water'), Patch(color='#e66101', label='flood'),
     Patch(color='#bdbdbd', label='unlabelled'), Patch(color='#0064c8', label='WC water'),
     plt.Line2D([], [], color='#ffd400', lw=1, label='labelled perm. water')]
h += [Patch(color=WCP[c], label=f'WC {WCN[c]}') for c in present if c != 80]
fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.17), handlelength=1.0, columnspacing=0.8, labelspacing=0.25)
save(fig, 'fig7')
json.dump(dict(a=dict(idx=int(ia), event=int(ev[ia]), balance=float(best)), b=dict(idx=int(ib), event=1111009),
               c=dict(idx=int(ic), event='EMSR273', tile=GM['samples'][ic]['tile'])), open('results_jstars/fig7_chips.json', 'w'), indent=1)
