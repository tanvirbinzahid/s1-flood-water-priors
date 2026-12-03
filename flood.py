"""2x2 experiment: {UNet scratch, frozen SSL4EO-S12 ViT-S/16 MAE (S1)} x {post, pre+post}.
Usage: python flood.py --arch unet|ssl --inp post|prepost --n 10|63|212 --seed 0
Eval: water IoU on valid pixels (label!=-1 and post not NaN), per split + cropland breakdown (WorldCover 40).
"""
import argparse, json, os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

MEAN = torch.tensor([-12.59, -20.26]).view(1, 2, 1, 1); STD = torch.tensor([5.26, 5.91]).view(1, 2, 1, 1)
ROOT = os.path.dirname(os.path.abspath(__file__))


def load():
    m = pd.read_csv(f'{ROOT}/manifest_final.csv')
    X = np.load(f'{ROOT}/cache/X.npy', mmap_mode='r'); Y = np.load(f'{ROOT}/cache/Y.npy'); WC = np.load(f'{ROOT}/cache/WC.npy')
    PR = np.load(f'{ROOT}/cache/PRIOR.npy', mmap_mode='r') if os.path.exists(f'{ROOT}/cache/PRIOR.npy') else None
    return m, XP(X, PR), Y, WC


class XP:
    """Chip store: __getitem__(idx) -> (B,8,H,W) = [post(2), pre(2), prior_median(2), prior_std(2)] raw dB (NaN allowed)."""
    def __init__(s, X, PR): s.X, s.PR = X, PR
    def __getitem__(s, idx):
        x = np.asarray(s.X[idx]); p = np.asarray(s.PR[idx]) if s.PR is not None else np.full((x.shape[0], 4) + x.shape[2:], np.nan, np.float32)
        return np.concatenate([x, p], 1)


def _norm(t, fill=-20.0):
    t = torch.nan_to_num(t, nan=fill).clamp(-40, 10)
    return (t - MEAN.to(t.device)) / STD.to(t.device)


def prep(x, inp='prepost'):
    """x: (B,8,H,W) raw. Returns model input (B,C,H,W) and post-validity mask (B,H,W).
    post: 2ch | prepost: post+pre 4ch | prior: post+median-prior 4ch | anom: post + z-anomaly + temporal std 6ch"""
    post, pre, med, sd = x[:, :2], x[:, 2:4], x[:, 4:6], x[:, 6:8]
    vpost = torch.isfinite(post).all(1)
    P = _norm(post)
    if inp == 'post': return P, vpost
    if inp == 'prepost': return torch.cat([P, _norm(pre)], 1), vpost
    if inp in ('priorc', 'anomc'):
        # per-chip, per-band offset so the prior's median matches the post image's median (flooded share is small, so robust)
        B = post.shape[0]
        def med_(t): return torch.nanmedian(t.reshape(B, 2, -1), dim=2).values.view(B, 2, 1, 1)
        off = torch.nan_to_num(med_(post) - med_(med), nan=0.0)
        med = med + off
        inp = 'prior' if inp == 'priorc' else 'anom'
    if inp == 'prior': return torch.cat([P, _norm(med)], 1), vpost
    if inp == 'anom':
        both = torch.isfinite(med).all(1, keepdim=True) * torch.isfinite(post).all(1, keepdim=True)
        z = ((torch.nan_to_num(post, nan=-20.0) - torch.nan_to_num(med, nan=-20.0)) / (torch.nan_to_num(sd, nan=1.0) + 1.0)).clamp(-6, 6) / 3
        z = z * both
        return torch.cat([P, z, torch.nan_to_num(sd, nan=1.0).clamp(0, 10) / 3], 1), vpost
    raise ValueError(inp)


class Block(nn.Sequential):
    def __init__(s, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(s, cin, base=32, depth=5, ncls=2):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        s.enc = nn.ModuleList([Block(cin if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(depth - 1, 0, -1)])
        s.dec = nn.ModuleList([Block(ch[i - 1] * 2, ch[i - 1]) for i in range(depth - 1, 0, -1)])
        s.head = nn.Conv2d(ch[0], ncls, 1)

    def forward(s, x):
        sk = []
        for i, e in enumerate(s.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); sk.append(x)
        x = sk.pop()
        for u, d in zip(s.up, s.dec):
            x = d(torch.cat([u(x), sk.pop()], 1))
        return s.head(x)


class SSLSeg(nn.Module):
    """Frozen SSL4EO-S12 MAE ViT-S/16 (2-ch S1). pre+post: encoder run on each, tokens concatenated. Light conv decoder."""
    def __init__(s, n_img):
        super().__init__()
        import timm
        from torchgeo.models import vit_small_patch16_224, ViTSmall16_Weights
        ref = vit_small_patch16_224(weights=ViTSmall16_Weights.SENTINEL1_GRD_MAE)
        s.enc = timm.create_model('vit_small_patch16_224', pretrained=False, in_chans=2, num_classes=0, dynamic_img_size=True)
        s.enc.load_state_dict(ref.state_dict(), strict=False)
        for p in s.enc.parameters(): p.requires_grad = False
        s.enc.eval(); s.n_img = n_img
        c = 384 * n_img
        s.proj = nn.Sequential(nn.Conv2d(c, 256, 1), nn.BatchNorm2d(256), nn.ReLU(True))
        ups, ci = [], 256
        for co in (128, 64, 32, 32):  # x16 total
            ups += [nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(True)]; ci = co
        s.dec = nn.Sequential(*ups); s.head = nn.Conv2d(ci, 2, 1)

    def train(s, mode=True):
        super().train(mode); s.enc.eval(); return s

    def forward(s, x):
        H, W = x.shape[-2:]; feats = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for k in range(s.n_img):
                f = s.enc.forward_features(x[:, 2 * k:2 * k + 2])[:, 1:]
                feats.append(f.float().transpose(1, 2).reshape(x.shape[0], 384, H // 16, W // 16))
        return s.head(s.dec(s.proj(torch.cat(feats, 1))))


class SSLSeg2(nn.Module):
    """Stronger SSL arm: SSL4EO-S12 MAE ViT-S/16 (S1), multi-layer features (blocks 3,6,9,12) per image + CNN high-res stem skips
    (UNet-style decoder). finetune=False -> frozen encoder; True -> encoder fine-tuned (lr 0.1x)."""
    LAYERS = [2, 5, 8, 11]
    def __init__(s, cin, finetune=False, ncls=2):
        super().__init__()
        import timm
        from torchgeo.models import vit_small_patch16_224, ViTSmall16_Weights
        ref = vit_small_patch16_224(weights=ViTSmall16_Weights.SENTINEL1_GRD_MAE)
        s.enc = timm.create_model('vit_small_patch16_224', pretrained=False, in_chans=2, num_classes=0, dynamic_img_size=True)
        s.enc.load_state_dict(ref.state_dict(), strict=False)
        s.ft = finetune; s.n_img = cin // 2
        for p in s.enc.parameters(): p.requires_grad = finetune
        s.enc.eval()
        s.proj = nn.Sequential(nn.Conv2d(384 * len(s.LAYERS) * s.n_img, 256, 1), nn.BatchNorm2d(256), nn.ReLU(True))
        s.s1 = Block(cin, 32); s.s2 = Block(32, 64); s.s4 = Block(64, 128); s.s8 = Block(128, 192)
        s.d8 = Block(256 + 192, 192); s.d4 = Block(192 + 128, 128); s.d2 = Block(128 + 64, 64); s.d1 = Block(64 + 32, 32)
        s.head = nn.Conv2d(32, ncls, 1)

    def train(s, mode=True):
        super().train(mode); s.enc.eval(); return s

    def forward(s, x):
        H, W = x.shape[-2:]; feats = []
        ctx = torch.enable_grad() if s.ft else torch.no_grad()
        with ctx, torch.autocast('cuda', dtype=torch.float16):
            for k in range(s.n_img):
                fs = s.enc.forward_intermediates(x[:, 2 * k:2 * k + 2], indices=s.LAYERS, norm=False, output_fmt='NCHW', intermediates_only=True)
                feats += [f.float() for f in fs]
        z = s.proj(torch.cat(feats, 1))
        e1 = s.s1(x); e2 = s.s2(F.max_pool2d(e1, 2)); e4 = s.s4(F.max_pool2d(e2, 2)); e8 = s.s8(F.max_pool2d(e4, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
        z = F.interpolate(z, size=e8.shape[-2:], mode='bilinear', align_corners=False)
        d = s.d8(torch.cat([z, e8], 1)); d = s.d4(torch.cat([up(d), e4], 1)); d = s.d2(torch.cat([up(d), e2], 1)); d = s.d1(torch.cat([up(d), e1], 1))
        return s.head(d)


def d4(x, y, k, flip):
    x = torch.rot90(x, k, (-2, -1)); y = torch.rot90(y, k, (-2, -1))
    if flip: x = x.flip(-1); y = y.flip(-1)
    return x, y


@torch.no_grad()
def predict(model, X, idx, inp, dev, bs=4):
    model.eval(); P = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.ascontiguousarray(X[idx[i:i + bs]])).to(dev)
        xn, vpost = prep(x, inp)
        with torch.autocast('cuda', dtype=torch.float16):
            lo = model(xn)
        P.append((lo.float().argmax(1).cpu().numpy().astype(np.uint8), vpost.cpu().numpy()))
    return np.concatenate([p for p, _ in P]), np.concatenate([v for _, v in P])


def metrics(pred, y, valid, wc=None, crop=None):
    v = valid & (y != -1)
    if crop is not None: v = v & (wc == 40 if crop else wc != 40)
    p, t = pred[v] == 1, y[v] == 1
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    return dict(iou=float(tp / max(tp + fp + fn, 1)), prec=float(tp / max(tp + fp, 1)), rec=float(tp / max(tp + fn, 1)),
                fpr_px=int(fp), tp=int(tp), fn=int(fn), n_valid=int(v.sum()))


def evaluate(pred, idx, Y, WC, valid):
    y = Y[idx]; wc = WC[idx]
    return dict(all=metrics(pred, y, valid), crop=metrics(pred, y, valid, wc, True), noncrop=metrics(pred, y, valid, wc, False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True); ap.add_argument('--inp', required=True)
    ap.add_argument('--n', type=int, required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--holdout', default=None); ap.add_argument('--save_model', default=None); ap.add_argument('--steps', type=int, default=None); ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--eval_every', type=int, default=200); ap.add_argument('--out', default=f'{ROOT}/results')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tag = f'{a.arch}_{a.inp}_n{a.n}_s{a.seed}' + (f'_ho{a.holdout}' if a.holdout else ''); fn = f'{a.out}/{tag}.json'
    if os.path.exists(fn): print('exists', fn); return
    dev = 'cuda'; m, X, Y, WC = load()
    ev = (m.event != a.holdout) if a.holdout else np.ones(len(m), bool)
    tr_all = m.idx[(m.final == 'train') & ev].values; rng = np.random.RandomState(1000 + a.seed)
    tr = np.sort(rng.permutation(tr_all)[:a.n])
    va = m.idx[(m.final == 'valid') & ev].values; te = m.idx[(m.final == 'test') & ev].values
    ho = m.idx[(m.event == a.holdout) & m.pre_ok].values if a.holdout else m.idx[m.final == 'heldout_SriLanka'].values
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cin = {'post': 2, 'prepost': 4, 'prior': 4, 'anom': 6, 'priorc': 4, 'anomc': 6}[a.inp]
    model = (UNet(cin) if a.arch == 'unet' else SSLSeg2(cin, a.arch == 'sslft') if a.arch in ('ssl2', 'sslft') else SSLSeg(cin // 2)).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    enc_p = [p for n_, p in model.named_parameters() if n_.startswith('enc.') and p.requires_grad]; oth_p = [p for n_, p in model.named_parameters() if not n_.startswith('enc.') and p.requires_grad]
    steps = a.steps or {10: 1000, 63: 1600, 212: 2400}[a.n]
    base_lr = 1e-3 if a.arch in ('ssl', 'ssl2', 'sslft') else 2e-3
    opt = torch.optim.AdamW([dict(params=oth_p, lr=base_lr)] + ([dict(params=enc_p, lr=base_lr * 0.1)] if enc_p else []), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in opt.param_groups], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(); Xtr = torch.from_numpy(X[tr]); Ytr = torch.from_numpy(Y[tr].astype(np.int64))
    best, best_state, hist, t0 = -1, None, [], time.time()
    for step in range(1, steps + 1):
        model.train()
        b = torch.from_numpy(rng.randint(0, len(tr), a.bs))
        x, y = Xtr[b].to(dev), Ytr[b].to(dev)
        k, fl = int(rng.randint(4)), bool(rng.randint(2))
        x, y = d4(x, y, k, fl)
        xn, vpost = prep(x, a.inp)
        y = y.clone(); y[~vpost] = -1
        with torch.autocast('cuda', dtype=torch.float16):
            lo = model(xn)
        lo = lo.float(); loss = F.cross_entropy(lo, y, ignore_index=-1)
        pr = lo.softmax(1)[:, 1]; msk = (y != -1).float(); tg = (y == 1).float()
        loss = loss + 1 - (2 * (pr * tg * msk).sum() + 1) / ((pr * msk).sum() + (tg * msk).sum() + 1)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if step % a.eval_every == 0 or step == steps:
            pv, vv = predict(model, X, va, a.inp, dev); iou = metrics(pv, Y[va], vv)['iou']
            hist.append((step, float(loss), iou)); print(tag, step, f'loss {loss.item():.3f} val_iou {iou:.4f} t {time.time()-t0:.0f}s', flush=True)
            if iou > best: best = iou; best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if a.save_model: torch.save(best_state, a.save_model)
    res = dict(tag=tag, arch=a.arch, inp=a.inp, n=a.n, seed=a.seed, steps=steps, val_iou=best, train_idx=tr.tolist(), hist=hist, secs=time.time() - t0)
    for name, idx in (('val', va), ('test', te), ('heldout', ho)):
        p, v = predict(model, X, idx, a.inp, dev); res[name] = evaluate(p, idx, Y, WC, v)
    json.dump(res, open(fn, 'w')); print(tag, 'val', round(best, 4), 'test', round(res['test']['all']['iou'], 4), 'heldout', round(res['heldout']['all']['iou'], 4))


if __name__ == '__main__':
    main()
