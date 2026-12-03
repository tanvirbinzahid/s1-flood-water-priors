"""Anomaly diagnostics (read-only). Usage: anomaly_diag.py A|B  -> writes results_jstars/anomaly_{A,B}.json
A: Kuro Siwo event 1111009 vs others. B: GEOID-Flood EMSR273 (pre stacking loss)."""
import json, sys, glob, os, collections
import numpy as np
R = './'; OUT = R + 'results_jstars/'; os.makedirs(OUT, exist_ok=True)
rng = np.random.RandomState(0)
PCT = [25, 50, 75]


def q(a):
    if len(a) == 0: return None
    return [float(np.percentile(a, p)) for p in PCT]


def sample(a, n=3000):
    return a if len(a) <= n else a[rng.choice(len(a), n, replace=False)]


def chunkloop(X, idxs, fn, bs=64):
    for i in range(0, len(idxs), bs):
        b = idxs[i:i + bs]
        fn(b, np.asarray(X[b]).astype(np.float32))


def acc_stats(X, Y, WC, idxs, chans, maxchips=None):
    """chans: dict name->(channel tuple) e.g. 'ev_VV':(0,0). Returns label counts, WC cross counts, pixel samples per class."""
    if maxchips and len(idxs) > maxchips:
        idxs = np.sort(rng.choice(idxs, maxchips, replace=False))
    lab = np.zeros(4, np.int64)                        # Y class counts
    wcxy = np.zeros((256, 4), np.int64)                # WC value x Y class
    samp = {c: {k: [] for k in range(3)} for c in chans}
    # paired samples (event - pre) for dry
    def fn(b, x):
        y = np.asarray(Y[b]).astype(np.int64); w = np.asarray(WC[b]).astype(np.int64)
        yy = np.clip(y, 0, 3)
        lab[:] += np.bincount(yy.ravel(), minlength=4)
        wcxy[:] += np.bincount((w * 4 + yy).ravel(), minlength=1024).reshape(256, 4)
        for k in range(3):
            m = (y == k)
            for c, ch in chans.items():
                v = x[(slice(None),) + ch][m]
                v = v[np.isfinite(v)]
                if len(v): samp[c][k].append(sample(v, 400))
    chunkloop(X, idxs, fn)
    for c in samp:
        for k in range(3):
            samp[c][k] = np.concatenate(samp[c][k]) if samp[c][k] else np.array([])
    return lab, wcxy, samp, len(idxs)


def wc_summary(lab, wcxy):
    out = {}
    tot = lab[:3].sum()
    out['label_share_of_valid'] = {'dry': lab[0] / tot, 'perm': lab[1] / tot, 'flood': lab[2] / tot}
    out['ignore_share_of_all'] = lab[3] / lab.sum()
    w = wcxy[80]
    # WC water (80) vs label perm
    tp = w[1]; fp = w[0] + w[2]; fn = lab[1] - tp
    out['wc80_vs_perm'] = {'precision': tp / max(tp + fp, 1), 'recall': tp / max(lab[1], 1), 'n_wc80_valid': int(w[:3].sum()), 'n_perm': int(lab[1])}
    out['flood_under_wc80'] = w[2] / max(lab[2], 1)
    out['wc80_share_of_pixels_valid'] = w[:3].sum() / tot
    # WC composition under flood pixels
    fl = wcxy[:, 2]; comp = {int(k): float(fl[k] / max(fl.sum(), 1)) for k in np.nonzero(fl)[0] if fl[k] / max(fl.sum(), 1) > 0.005}
    out['wc_under_flood'] = comp
    dr = wcxy[:, 0]; out['wc_under_dry'] = {int(k): float(dr[k] / max(dr.sum(), 1)) for k in np.nonzero(dr)[0] if dr[k] / max(dr.sum(), 1) > 0.03}
    return out


def tolist(o):
    if isinstance(o, dict): return {str(k): tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tolist(v) for v in o]
    if isinstance(o, np.ndarray): return tolist(o.tolist())
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return o


def iou_from(cnt):
    c = np.array(cnt, float); return c[0] / max(c.sum(), 1)


def pe_ious(files, key, arm):
    """pooled & per-event IoU of class `key` for arm in base/sup (counts [tp,fp,fn])."""
    agg = collections.defaultdict(lambda: np.zeros(3))
    for f in files:
        r = json.load(open(f))
        for e, d in r['per_event'].items():
            if d.get(arm): agg[e] += np.array(d[arm][key], float)
    return {e: float(v[0] / max(v.sum(), 1)) for e, v in agg.items()}, agg


def partA():
    m = json.load(open(R + 'cache_ks/test_GRD/meta.json')); S = m['samples']; N = m['N']
    X = np.memmap(R + 'cache_ks/test_GRD/X.f16', np.float16, 'r', shape=(N, 3, 2, 224, 224))
    Y = np.memmap(R + 'cache_ks/test_GRD/Y.i8', np.int8, 'r', shape=(N, 224, 224))
    WC = np.memmap(R + 'cache_ks/test_GRD/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
    act = np.array([s['actid'] for s in S]); evs = sorted(set(act.tolist()))
    folds = json.load(open(R + 'cache_ks/test_GRD/cv_folds.json'))
    f2 = folds['folds']['2']
    res = {'cv_fold2': {k: v for k, v in f2.items()}, 'n_events_total': len(evs), 'per_event': {}}
    chans = {'ev_VV': (0, 0), 'ev_VH': (0, 1), 'p1_VV': (1, 0), 'p1_VH': (1, 1)}
    for e in evs:
        idx = np.nonzero(act == e)[0]; ss = [S[i] for i in idx]
        MAXC = None if e == 1111009 else 300
        lab, wcxy, samp, nuse = acc_stats(X, Y, WC, idx, chans, MAXC)
        d = wc_summary(lab, wcxy)
        d['n_chips'] = len(idx); d['n_chips_pixel_stats'] = nuse
        d['label_counts'] = lab
        bs = np.array([s['bounds_3857'] for s in ss]); cx = (bs[:, 0] + bs[:, 2]) / 2; cy = (bs[:, 1] + bs[:, 3]) / 2
        lon = np.degrees(cx.mean() / 6378137.0); lat = np.degrees(2 * np.arctan(np.exp(cy.mean() / 6378137.0)) - np.pi / 2)
        d['centroid_lonlat'] = [lon, lat]
        d['extent_lon'] = [float(np.degrees(cx.min() / 6378137.0)), float(np.degrees(cx.max() / 6378137.0))]
        d['n_aoi'] = len(set(s['aoiid'] for s in ss)); d['n_grid'] = len(set(s['grid_id'] for s in ss))
        d['flood_dates'] = sorted(set(s['flood_date'][:10] for s in ss))
        dd = collections.Counter(); gaps = collections.defaultdict(list)
        import datetime as dt
        P = lambda s: dt.date.fromisoformat(s[:10])
        for s in ss:
            D = s['dates']
            if 'MS1' in D:
                if 'SL1' in D: gaps['ev-pre1_days'].append((P(D['MS1']) - P(D['SL1'])).days)
                if 'SL2' in D: gaps['ev-pre2_days'].append((P(D['MS1']) - P(D['SL2'])).days)
        d['gaps'] = {k: [float(np.min(v)), float(np.median(v)), float(np.max(v))] for k, v in gaps.items()}
        d['mean_valid_frac'] = float(np.mean([s['valid_frac'] for s in ss]))
        for c in chans:
            d['bs_' + c] = {cls: q(samp[c][k]) for k, cls in enumerate(['dry', 'perm', 'flood'])}
        d['dry_minus_flood_med_ev_VV'] = (np.median(samp['ev_VV'][0]) - np.median(samp['ev_VV'][2])) if len(samp['ev_VV'][2]) and len(samp['ev_VV'][0]) else None
        d['dry_minus_flood_med_ev_VH'] = (np.median(samp['ev_VH'][0]) - np.median(samp['ev_VH'][2])) if len(samp['ev_VH'][2]) and len(samp['ev_VH'][0]) else None
        # dry offset: event minus pre1 medians on dry pixels (pooled-sample medians difference)
        d['dry_offset_ev_minus_pre1_VV'] = float(np.median(samp['ev_VV'][0]) - np.median(samp['p1_VV'][0])) if len(samp['ev_VV'][0]) else None
        d['flood_ev_minus_pre1_VV'] = float(np.median(samp['ev_VV'][2]) - np.median(samp['p1_VV'][2])) if len(samp['ev_VV'][2]) else None
        res['per_event'][str(e)] = d
        print(e, len(idx), flush=True)
    # IoU from result files (per-event only; no per-chip info stored)
    files = {a: sorted(glob.glob(R + 'results_ks_cv/ks_moco_%s_n212_s*_cv2.json' % a)) for a in ('ev', 'evwc')}
    res['result_files'] = {a: [os.path.basename(f) for f in v] for a, v in files.items()}
    iou = {}
    for a, fl in files.items():
        for arm in ('base', 'sup'):
            for key in ('flood',):
                v, agg = pe_ious(fl, key, arm)
                if not agg: continue   # arm absent for this model (e.g. no suppression result for evwc)
                tot = sum(agg.values()); no = sum((x for e, x in agg.items() if e != '1111009'), np.zeros(3))
                iou['%s_%s_%s' % (a, arm, key)] = {'per_event': v, 'pooled': float(tot[0] / tot.sum()), 'pooled_excl_1111009': float(no[0] / no.sum()) if np.any(np.asarray(no) != 0) else None}
    res['iou'] = iou
    # per-seed pooled for 1111009 only
    ps = {}
    for a, fl in files.items():
        for f in fl:
            r = json.load(open(f)); e = r['per_event']['1111009']
            ps['%s/%s' % (a, os.path.basename(f))] = {arm: iou_from(e[arm]['flood']) for arm in ('base', 'sup') if e.get(arm)}
            ps['%s/%s' % (a, os.path.basename(f))]['test_flood_iou'] = r['test']['flood']
    res['per_seed_1111009'] = ps
    json.dump(tolist(res), open(OUT + 'anomaly_A.json', 'w'), indent=1)


def partB():
    import rasterio
    root = R + 'dataset/geoid_flood/v1.0/geoid-flood/'
    res = {}
    # IoU per event from result files
    arms = {a: sorted(glob.glob(R + 'results_geoid/geoid_moco_%s_n212_s*.json' % a)) for a in ('ev', 'evpre', 'evprem')}
    res['result_files'] = {a: [os.path.basename(f) for f in v] for a, v in arms.items()}
    ie = {}
    for a, fl in arms.items():
        v, agg = pe_ious(fl, 'flood', 'base'); ie[a] = v
        # per-seed
        ie[a + '_perseed'] = {os.path.basename(f): iou_from(json.load(open(f))['per_event']['EMSR273']['base']['flood']) for f in fl}
        ie[a + '_counts'] = agg['EMSR273']
        vs, aggs = pe_ious(fl, 'flood', 'sup'); ie[a + '_sup'] = vs
    res['emsr273_flood_iou'] = ie
    # catalog
    import pandas as pd
    cat = pd.read_parquet(root + 'tile_catalog.parquet')
    res['catalog_columns'] = cat.columns.tolist()
    e = cat[cat.event_id == 'EMSR273']
    res['catalog_splits_EMSR273'] = e.split.value_counts().to_dict()
    res['catalog_EMSR273_fields'] = {c: sorted(set(map(str, e[c].tolist())))[:5] for c in ['delineation_time_post', 'delineation_time_pre', 'event_time', 'countries', 'utm_crs'] if c in e}
    # tile files: dates
    ms = json.load(open(R + 'cache_geoid/test/meta.json'))['samples']
    tiles = sorted(set(s['tile'] for s in ms if s['event_id'] == 'EMSR273'))
    import re
    res['tile_dates'] = {}
    for t in tiles:
        ev, a, b = t.split('-'); d = root + '%s-%s/s1grd/' % (ev, a)
        fs = [os.path.basename(f) for f in glob.glob(d + t + '_s1grd_*')]
        res['tile_dates'][t] = fs
    # splits in other cache dirs
    res['n_chips_EMSR273_by_cache_split'] = {sp: sum(1 for s in json.load(open(R + 'cache_geoid/%s/meta.json' % sp))['samples'] if s['event_id'] == 'EMSR273') for sp in ('train', 'val', 'test', 'heldout')}
    import datetime as dt
    gaps = {}
    for t, fs in res['tile_dates'].items():
        pre = [re.search(r'pre_(\d{8}T\d{6})', f).group(1) for f in fs if '_pre_' in f]; post = [re.search(r'post_(\d{8}T\d{6})', f).group(1) for f in fs if '_post_' in f]
        gaps[t] = [pre, post, (dt.datetime.strptime(post[0], '%Y%m%dT%H%M%S') - dt.datetime.strptime(pre[0], '%Y%m%dT%H%M%S')).days if pre and post else None]
    res['tile_pre_post_gap_days'] = gaps
    # pixel analysis
    def analyse(sel, name):
        sidx = np.array([i for i, s in enumerate(ms) if sel(s)])
        N = len(ms)
        X = np.memmap(R + 'cache_geoid/test/X.f16', np.float16, 'r', shape=(N, 2, 2, 224, 224))
        Y = np.memmap(R + 'cache_geoid/test/Y.i8', np.int8, 'r', shape=(N, 224, 224))
        WC = np.memmap(R + 'cache_geoid/test/WC.u8', np.uint8, 'r', shape=(N, 224, 224))
        chans = {'post_VV': (0, 0), 'post_VH': (0, 1), 'pre_VV': (1, 0), 'pre_VH': (1, 1)}
        lab, wcxy, samp, n = acc_stats(X, Y, WC, sidx, chans)
        d = wc_summary(lab, wcxy); d['n_chips'] = n; d['label_counts'] = lab
        for c in chans: d['bs_' + c] = {cls: q(samp[c][k]) for k, cls in enumerate(['dry', 'perm', 'flood'])}
        d['dry_offset_post_minus_pre_VV_median'] = (float(np.median(samp['post_VV'][0]) - np.median(samp['pre_VV'][0])) if len(samp['post_VV'][0]) else None)
        d['dry_offset_post_minus_pre_VH_median'] = float(np.median(samp['post_VH'][0]) - np.median(samp['pre_VH'][0])) if len(samp['post_VH'][0]) else None
        # flood pixel: fraction dark in pre (VV < thresholds), and in post; use exact pixel-level over all flood pixels
        thr = [-18, -20, -22]; cnt = {t: 0 for t in thr}; cntp = {t: 0 for t in thr}; nf = 0
        dry_dark = {t: 0 for t in thr}; nd = 0; dry_off = []
        dv_hist = []
        def fn(b, x):
            nonlocal nf, nd
            y = np.asarray(Y[b]); f = (y == 2); dm = (y == 0)
            pre = x[:, 1, 0]; post = x[:, 0, 0]
            nf += f.sum(); nd += dm.sum()
            for t in thr:
                cnt[t] += ((pre < t) & f).sum(); cntp[t] += ((post < t) & f).sum(); dry_dark[t] += ((pre < t) & dm).sum()
            dry_off.append(float(np.median((post - pre)[dm])) if dm.sum() > 100 else np.nan)
        chunkloop(X, sidx, fn, 32)
        d['flood_px'] = int(nf); d['flood_pre_VV_below'] = {str(t): cnt[t] / max(nf, 1) for t in thr}; d['flood_post_VV_below'] = {str(t): cntp[t] / max(nf, 1) for t in thr}
        d['dry_pre_VV_below'] = {str(t): dry_dark[t] / max(nd, 1) for t in thr}
        do = np.array(dry_off); do = do[np.isfinite(do)]
        d['per_chip_dry_offset_VV'] = {'n': int(len(do)), 'q05_25_50_75_95': [float(np.percentile(do, p)) for p in (5, 25, 50, 75, 95)] if len(do) else None}
        return d
    res['EMSR273'] = analyse(lambda s: s['event_id'] == 'EMSR273', 'EMSR273')
    # per tile
    res['EMSR273_per_tile'] = {}
    for t in tiles:
        res['EMSR273_per_tile'][t] = analyse(lambda s, t=t: s['tile'] == t, t)
        pt = res['EMSR273_per_tile'][t]
        res['EMSR273_per_tile'][t] = {k: pt[k] for k in ('n_chips', 'label_share_of_valid', 'dry_offset_post_minus_pre_VV_median', 'dry_offset_post_minus_pre_VH_median', 'flood_px', 'flood_pre_VV_below', 'per_chip_dry_offset_VV')}
    # reference: all other test events (subsampled)
    others = [i for i, s in enumerate(ms) if s['event_id'] != 'EMSR273']
    ev_ids = sorted(set(s['event_id'] for s in ms))
    res['other_test_events'] = {}
    for eid in ev_ids:
        if eid == 'EMSR273': continue
        d = analyse(lambda s, eid=eid: s['event_id'] == eid, eid)
        res['other_test_events'][eid] = {k: d[k] for k in ('n_chips', 'label_share_of_valid', 'flood_under_wc80', 'dry_offset_post_minus_pre_VV_median', 'flood_px', 'flood_pre_VV_below', 'dry_pre_VV_below', 'bs_post_VV', 'bs_pre_VV')}
        print(eid, flush=True)
    json.dump(tolist(res), open(OUT + 'anomaly_B.json', 'w'), indent=1)


if __name__ == '__main__':
    {'A': partA, 'B': partB}[sys.argv[1]]()
