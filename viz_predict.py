"""v10 qualitative comparison: predictions of five seed-0 Kuro Siwo models on the official test chips, and chip selection by
fixed, stated rules (no hand-picking). Models (all MoCo ResNet-50 U-Net, 212 labels, seed 0):
  ev      models_ks/ks_moco_ev_n212_s0.pt          (event image only; suppression = WorldCover veto on its logits)
  evwc    models_ks/ks_moco_evwc_n212_s0.pt        (re-trained for illustration, queue_viz.sh)
  evpre   models_ks/ks_moco_evpre_n212_s0.pt       (re-trained for illustration, queue_viz.sh)
  evprem  models_ks/ks_moco_evprem_n212_s0.pt      (published matched pre-event model)
Input construction mirrors flood_ks.py (verified identical for evprem by iso_match_ks.py).
Selection rules (flood IoU per chip on labelled pixels; candidates need >=5% flood pixels):
  A suppression helps most: max(ev+sup - ev) among chips with >=5% permanent water
  B suppression hurts most: min(ev+sup - ev)
  C conditioning helps most: max(evwc - ev), excluding events 562 and 1111002 (shown under D)
  D radiometric failure: event 562 chip with max(evprem - evpre)
  E typical chip: largest test event (1111013), chip whose ev IoU is closest to that event's median ev IoU
Writes results_jstars/viz_chips.npz (inputs + predictions of the selected chips) and viz_chip_metrics.npz (per-chip IoUs)."""
import json

import numpy as np
import segmentation_models_pytorch as smp
import torch

dev = 'cuda'; C = 'cache_ks/test_GRD'
TEST = [321, 561, 445, 562, 411, 1111002, 277, 1111007, 205, 1111013]
M = json.load(open(f'{C}/meta.json')); N = M['N']; S = M['samples']
X = np.memmap(f'{C}/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
Y = np.memmap(f'{C}/Y.i8', np.int8, 'r', shape=(N, 224, 224)); W = np.memmap(f'{C}/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
ev = np.array([s['actid'] for s in S]); te = np.where(np.isin(ev, TEST))[0]
SH = json.load(open(f'{C}/pre_shift_q75.json'))
MEAN = torch.tensor([-12.59, -20.26], device=dev).view(1, 2, 1, 1); STD = torch.tensor([5.26, 5.91], device=dev).view(1, 2, 1, 1)
CIN = dict(ev=2, evwc=3, evpre=4, evprem=4)


def load(name):
    m = smp.Unet('resnet50', encoder_weights=None, in_channels=CIN[name], classes=3)
    m.load_state_dict(torch.load(f'models_ks/ks_moco_{name}_n212_s0.pt', map_location='cpu', weights_only=True))
    return m.to(dev).eval()


def inputs(name, x, w, idx):
    p = [(x[:, 0] - MEAN) / STD]
    if name == 'evwc':
        p.append(torch.from_numpy((w == 80).astype(np.float32)).to(dev)[:, None])
    if name == 'evpre':
        p.append((x[:, 1] - MEAN) / STD)
    if name == 'evprem':
        sh = torch.from_numpy(np.array([SH[str(int(ev[k]))] for k in idx], np.float32)).to(dev)[:, :, None, None]
        p.append((x[:, 1] + sh - MEAN) / STD)
    return torch.cat(p, 1)


def chip_iou(p, y):
    v = y >= 0; q = (p == 2) & v; t = (y == 2) & v
    tp = (q & t).sum((1, 2)); u = (q | t).sum((1, 2))
    return np.where(u > 0, tp / np.maximum(u, 1), np.nan)


@torch.no_grad()
def predict(name, idx, keep=False):
    m = load(name); out, sup, ious, ious_sup = [], [], [], []
    for i in range(0, len(idx), 32):
        b = idx[i:i + 32]; x = torch.from_numpy(np.asarray(X[b], np.float32)).to(dev); w = np.asarray(W[b])
        with torch.autocast('cuda', dtype=torch.float16):
            lo = m(inputs(name, x, w, b)).float()
        p = lo.argmax(1).cpu().numpy(); y = np.asarray(Y[b]).astype(np.int64); y[y == 3] = -1
        ious.append(chip_iou(p, y))
        if name == 'ev':
            lo2 = lo.clone(); lo2[:, 2] = -1e9; pv = lo2.argmax(1).cpu().numpy(); ps = np.where(w == 80, pv, p)
            ious_sup.append(chip_iou(ps, y))
            if keep: sup.append(ps)
        if keep: out.append(p)
    del m; torch.cuda.empty_cache()
    r = dict(iou=np.concatenate(ious))
    if ious_sup: r['iou_sup'] = np.concatenate(ious_sup)
    if keep: r['pred'] = np.concatenate(out); r['pred_sup'] = np.concatenate(sup) if sup else None
    return r


R = {k: predict(k, te) for k in ('ev', 'evwc', 'evpre', 'evprem')}
yv = np.concatenate([np.asarray(Y[te[i:i + 512]]) for i in range(0, len(te), 512)])
lab = (yv >= 0) & (yv != 3); fl = ((yv == 2) & lab).sum((1, 2)) / np.maximum(lab.sum((1, 2)), 1); pw = ((yv == 1) & lab).sum((1, 2)) / np.maximum(lab.sum((1, 2)), 1)
np.savez('results_jstars/viz_chip_metrics.npz', idx=te, event=ev[te], flood_frac=fl, perm_frac=pw,
         **{f'iou_{k}': v['iou'] for k, v in R.items()}, iou_evsup=R['ev']['iou_sup'])
ok = (fl >= 0.05) & np.isfinite(R['ev']['iou'])
d_sup = R['ev']['iou_sup'] - R['ev']['iou']; d_wc = R['evwc']['iou'] - R['ev']['iou']; d_m = R['evprem']['iou'] - R['evpre']['iou']
sel = {}
c = np.where(ok & (pw >= 0.05))[0]; sel['A'] = int(c[np.nanargmax(d_sup[c])])
c = np.where(ok)[0]; sel['B'] = int(c[np.nanargmin(d_sup[c])])
c = np.where(ok & np.isfinite(d_wc) & ~np.isin(ev[te], [562, 1111002]))[0]; sel['C'] = int(c[np.nanargmax(d_wc[c])])   # D covers the two mismatch events
c = np.where(ok & (ev[te] == 562) & np.isfinite(d_m))[0]; sel['D'] = int(c[np.nanargmax(d_m[c])])
c = np.where(ok & (ev[te] == 1111013))[0]; med = np.nanmedian(R['ev']['iou'][c]); sel['E'] = int(c[np.nanargmin(np.abs(R['ev']['iou'][c] - med))])
order = ['A', 'C', 'D', 'B', 'E']; pos = np.array([sel[k] for k in order]); gidx = te[pos]
P = {k: predict(k, gidx, keep=True) for k in ('ev', 'evwc', 'evpre', 'evprem')}
x = np.asarray(X[gidx], np.float32)
np.savez('results_jstars/viz_chips.npz', rules=np.array(order), gidx=gidx, event=ev[gidx], ev_vv=x[:, 0, 0], pre_vv=x[:, 1, 0],
         shift=np.array([SH[str(int(ev[k]))] for k in gidx], np.float32), wc=np.asarray(W[gidx]), y=np.asarray(Y[gidx]),
         p_ev=P['ev']['pred'], p_sup=P['ev']['pred_sup'], p_wc=P['evwc']['pred'], p_pre=P['evpre']['pred'], p_prem=P['evprem']['pred'],
         iou=np.stack([P['ev']['iou'], P['ev']['iou_sup'], P['evwc']['iou'], P['evpre']['iou'], P['evprem']['iou']], 1))
print('selected', dict(zip(order, gidx.tolist())), 'events', ev[gidx].tolist())
print('chip IoU [ev, ev+sup, evwc, evpre, evprem]:'); print(np.round(np.stack([P['ev']['iou'], P['ev']['iou_sup'], P['evwc']['iou'], P['evpre']['iou'], P['evprem']['iou']], 1), 3))
print('pooled-check seed0 ev chip-mean', np.nanmean(R['ev']['iou']).round(3))
