# v8 variant of fig25_placements2.py: terminology (input conditioning / prediction-time suppression); output fig25b_placements
"""Fig. 25 (clean version; supersedes fig25_placements.py): the three placements of permanent-water knowledge plus the
spatial control, drawn with real thumbnails from one Kuro Siwo test chip (event VV, pre-event VV, WorldCover water,
three-class label).

Rows: pre-event image stacked; WorldCover as an input channel; post-hoc WorldCover suppression (the layer bypasses the
network and vetoes flood afterwards); wrong-chip control. Right column: what each placement requires.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figstyle_jstars import C, W2, save

M = json.load(open('cache_ks/test_GRD/meta.json')); S = M['samples']; N = M['N']
X = np.memmap('cache_ks/test_GRD/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
Y = np.memmap('cache_ks/test_GRD/Y.i8', np.int8, 'r', shape=(N, 224, 224))
W = np.memmap('cache_ks/test_GRD/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
TEST = {321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013}
cand = [i for i, s in enumerate(S) if s['actid'] in TEST and 15 < s['pflood'] < 40 and 6 < s['pwater'] < 25 and s['valid_frac'] > 0.99]
best = max(cand, key=lambda i: min(S[i]['pflood'], 3 * S[i]['pwater']))
print('chip', best, 'event', S[best]['actid'], 'flood %', round(S[best]['pflood'], 1), 'perm %', round(S[best]['pwater'], 1))
ev = np.asarray(X[best, 0, 0], np.float32); pre = np.asarray(X[best, 1, 0], np.float32)
wc = (np.asarray(W[best]) == 80).astype(float); wrong = (np.asarray(W[(best + N // 2) % N]) == 80).astype(float)
lab = np.asarray(Y[best]).astype(float); lab[(lab > 2) | (lab < 0)] = np.nan
SAR = dict(cmap='gray', vmin=-25, vmax=0)
LAB = dict(cmap=ListedColormap(['#2b2b2b', '#4DA3D9', '#E8743B']), vmin=0, vmax=2)
WCK = dict(cmap=ListedColormap(['#2b2b2b', '#4DA3D9']), vmin=0, vmax=1)

FW, FH = W2, 5.0
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis('off')   # axes units = inches
T = 0.72                                    # thumbnail edge (in)
FS = 8


def thumb(x, y, img, kw, title=None):
    a = fig.add_axes([x / FW, y / FH, T / FW, T / FH]); a.imshow(img, interpolation='nearest', **kw)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color('#888888')
    if title:
        ax.text(x + T / 2, y + T + 0.04, title, ha='center', va='bottom', fontsize=FS, color='#333333', linespacing=1.0)


def box(x, y, w, text, ec):
    ax.add_patch(FancyBboxPatch((x, y + 0.14), w, T - 0.28, boxstyle='round,pad=0.02,rounding_size=0.06', fc='white', ec=ec, lw=1.0))
    ax.text(x + w / 2, y + T / 2, text, ha='center', va='center', fontsize=FS, color=C['ink'], linespacing=1.05)


def arrow(x0, y0, x1, y1, color='#555555', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, lw=0.9, color=color,
                                 connectionstyle=f'arc3,rad={rad}'))


G = 0.2
X_IN1 = 1.12; X_IN2 = X_IN1 + T + 0.1
X_NET = X_IN2 + T + G + 0.1; NW = 0.5
X_VETO = X_NET + NW + G; VW = 0.98
X_OUT = X_VETO + VW + G
X_REQ = X_OUT + T + 0.14
rows = [('Pre-event\nimage', (pre, SAR, 'pre-event\nVV'), False, 'second acquisition\nper event; retrain\non image pairs', C['pre']),
        ('Input\nconditioning', (wc, WCK, 'WorldCover\nwater'), False, 'static water layer;\nretrain with the\nlayer', C['unet']),
        ('Prediction-time\nsuppression', (wc, WCK, 'WorldCover\nwater'), True, 'static water layer\nonly; no retraining,\nany model', C['bad']),
        ('Control:\nwrong chip', (wrong, WCK, "another chip's\nwater"), False, 'same layer, wrong\nplace (is the gain\nspatial?)', '#7F7F7F')]
PITCH = 1.22
ys = [0.38 + PITCH * k for k in (3, 2, 1, 0)]
for i, ((name, (img2, kw2, t2), veto, need, col), y) in enumerate(zip(rows, ys)):
    ym = y + T / 2
    ax.text(0.04, ym, name, ha='left', va='center', fontsize=FS, fontweight='bold', color=col, linespacing=1.05)
    thumb(X_IN1, y, ev, SAR, 'event\nVV' if i == 0 else None)
    thumb(X_IN2, y, img2, kw2, None if veto else t2)
    box(X_NET, y, NW, 'U-Net', col)
    if veto:      # event image -> network; WorldCover bypasses the network and enters the veto
        xe = X_IN1 + T / 2; xn = X_NET + NW / 2; yt = y + T + 0.1       # event image rises above the WC thumbnail into the U-Net
        ax.plot([xe, xe, xn], [y + T + 0.01, yt, yt], color='#555555', lw=0.9, solid_capstyle='butt')
        arrow(xn, yt, xn, y + T - 0.14)
        arrow(X_IN2 + T / 2, y - 0.02, X_VETO + VW / 2, y + 0.14, color=col, rad=0.25)
    else:
        arrow(X_IN2 + T + 0.03, ym, X_NET - 0.03, ym)
    arrow(X_NET + NW + 0.03, ym, X_VETO - 0.03 if veto else X_OUT - 0.03, ym)
    if veto:
        box(X_VETO, y, VW, 'suppress flood\nwhere water', col)
        arrow(X_VETO + VW + 0.03, ym, X_OUT - 0.03, ym)
    thumb(X_OUT, y, lab, LAB, 'three-class\nmap' if i == 0 else None)
    ax.text(X_REQ, ym, need, ha='left', va='center', fontsize=FS, color='#222222', linespacing=1.1)
ax.text(X_REQ, ys[0] + T + 0.04, 'requires', ha='left', va='bottom', fontsize=FS, color='#333333')
ax.text(FW - 0.04, 0.02, 'map colours: dark = no water, blue = permanent water, orange = flood', ha='right', va='bottom',
        fontsize=FS, color='#444444')
save(fig, 'fig1')
