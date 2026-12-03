"""Build Kuro-Siwo-style cache from GEOID-Flood v1.0 (CPU only, resumable, append-only writes).

usage: python geoid_build_cache.py <train|val|test|heldout>

Tiles: catalog rows (tile_catalog.parquet) with is_valid and label+s1grd pre+s1grd post all present on disk.
  split from catalog 'split' column; 'heldout' = tree geoid-flood-heldout (all its rows are split=test in catalog).
Decode: s1grd tifs are float32 LINEAR sigma0 (NOT uint8 dB as README_local claimed); dB = 10*log10(x)
  as in dataset/geoid_flood/code/src/geoid_flood/datasets/geoid.py:_read_s1grd (L329-340). Invalid (non-finite, <=0, >1e3)
  -> no-data; here no-data and dB are clipped to [-30, 20] (no-data = -30 dB) so float16/normalisation stay sane.
Bands: band1=VV, band2=VH. pre/post are told apart by filename (_s1grd_pre_<date>, _s1grd_post_<date>); post date > event_time.
Crops: 4x4 grid, 224 px, row/col offsets 40+{0,224,448,672} (= 40,264,488,712; margins 40 left/top, 88 right/bottom).
X[n] = [post, pre] x [VV,VH]; Y 0 dry,1 perm water,2 flood,3 ignore (label 255 OR post S1 no-data).
valid_frac = fraction of crop pixels with Y!=3 AND pre S1 valid; crops with valid_frac<0.05 skipped.
pflood/pwater = fraction of ALL 224*224 px with Y==2 / Y==1.
"""
import os, sys, json, glob, re
import numpy as np, pandas as pd, rasterio
from pyproj import Transformer

split = sys.argv[1]
R = './dataset/geoid_flood/v1.0/'
OUT = f'./cache_geoid/{split}'; os.makedirs(OUT, exist_ok=True)
tree = 'geoid-flood-heldout' if split == 'heldout' else 'geoid-flood'
OFFS = [40 + 224 * i for i in range(4)]; S = 224; DBMIN, DBMAX = -30.0, 20.0

cat = pd.read_parquet(R + tree + '/tile_catalog.parquet')
cat['key'] = cat.event_id + '-' + cat.tile_id.astype(str) + '-' + cat.bbox_id.astype(str)
if split != 'heldout': cat = cat[cat.split == split]
cat = cat[cat.is_valid].sort_values('key')

PROG = f'{OUT}/progress.jsonl'; XF = f'{OUT}/X.f16'; YF = f'{OUT}/Y.i8'
done = {}; xs = ys = 0
if os.path.exists(PROG):
    for line in open(PROG):
        try: r = json.loads(line)
        except Exception: break
        done[r['key']] = r; xs, ys = r['x_end'], r['y_end']
for fn, sz in ((XF, xs), (YF, ys)):   # truncate any partial tile write
    if not os.path.exists(fn): open(fn, 'wb').close()
    with open(fn, 'r+b') as f: f.truncate(sz)
fx = open(XF, 'ab'); fy = open(YF, 'ab'); fp = open(PROG, 'a')
tfm = {}
def to3857(crs):
    if crs not in tfm: tfm[crs] = Transformer.from_crs(crs, 'EPSG:3857', always_xy=True)
    return tfm[crs]
def db(a):
    ok = np.isfinite(a) & (a > 0) & (a <= 1e3)
    d = 10 * np.log10(np.where(ok, a, 1.0))
    d = np.clip(d, DBMIN, DBMAX); d[~ok] = DBMIN
    return d.astype(np.float32), ok

n_skip_missing = 0; ntile = 0
for i, r in enumerate(cat.itertuples()):
    if r.key in done: continue
    d = f'{R}{tree}/{r.event_id}-{r.tile_id}/'
    pre = glob.glob(d + f's1grd/{r.key}_s1grd_pre_*.tif'); post = glob.glob(d + f's1grd/{r.key}_s1grd_post_*.tif')
    lab = d + f'label/{r.key}_label.tif'
    if not (pre and post and os.path.exists(lab)):
        fp.write(json.dumps(dict(key=r.key, skipped='missing', n=0, x_end=xs, y_end=ys)) + '\n'); fp.flush(); n_skip_missing += 1; continue
    try:
        with rasterio.open(pre[0]) as ds: A_pre = ds.read(); crs = ds.crs.to_string(); tr = ds.transform
        with rasterio.open(post[0]) as ds: A_post = ds.read()
        with rasterio.open(lab) as ds: L = ds.read(1)
    except Exception as e:
        fp.write(json.dumps(dict(key=r.key, skipped='readerr:' + str(e)[:80], n=0, x_end=xs, y_end=ys)) + '\n'); fp.flush(); continue
    if A_pre.shape != (2, 1024, 1024) or A_post.shape != (2, 1024, 1024) or L.shape != (1024, 1024):
        fp.write(json.dumps(dict(key=r.key, skipped='shape', n=0, x_end=xs, y_end=ys)) + '\n'); fp.flush(); continue
    dpre, vpre = db(A_pre); dpost, vpost = db(A_post)
    vpre = vpre.all(0); vpost = vpost.all(0)
    Y = np.where(L == 255, 3, L).astype(np.int8); Y[~vpost] = 3
    Yv = (Y != 3) & vpre
    t3 = to3857(crs); samples = []; xb = []; yb = []
    for ri, ro in enumerate(OFFS):
        for ci, co in enumerate(OFFS):
            sl = (slice(ro, ro + S), slice(co, co + S))
            vf = float(Yv[sl].mean())
            if vf < 0.05: continue
            y = Y[sl]
            x = np.stack([dpost[(slice(None),) + sl], dpre[(slice(None),) + sl]]).astype(np.float16)  # (2,2,224,224)
            x0, y0 = tr * (co, ro); x1, y1 = tr * (co + S, ro + S)
            cx = [x0, x1, x0, x1]; cy = [y0, y0, y1, y1]
            mx, my = t3.transform(cx, cy)
            samples.append(dict(event_id=r.event_id, tile=r.key, split=split, row=ro, col=co, valid_frac=round(vf, 4),
                                pflood=round(float((y == 2).mean()), 4), pwater=round(float((y == 1).mean()), 4),
                                bounds_3857=[round(min(mx), 1), round(min(my), 1), round(max(mx), 1), round(max(my), 1)],
                                crs=crs, affine=[tr.a, tr.b, tr.c + tr.a * co + tr.b * ro, tr.d, tr.e, tr.f + tr.d * co + tr.e * ro]))
            xb.append(x.tobytes()); yb.append(y.tobytes())
    for b in xb: fx.write(b)
    for b in yb: fy.write(b)
    fx.flush(); fy.flush(); os.fsync(fx.fileno()); os.fsync(fy.fileno())
    xs += sum(map(len, xb)); ys += sum(map(len, yb))
    fp.write(json.dumps(dict(key=r.key, n=len(samples), x_end=xs, y_end=ys, samples=samples)) + '\n'); fp.flush()
    ntile += 1
    if ntile % 50 == 0: print(split, i + 1, '/', len(cat), 'crops bytes', ys // (S * S), flush=True)

fx.close(); fy.close(); fp.close()
samples = []; ntiles = 0; skipped = []
for line in open(PROG):
    r = json.loads(line)
    if r.get('skipped'): skipped.append((r['key'], r['skipped']))
    else: ntiles += 1; samples += r['samples']
N = len(samples)
assert os.path.getsize(XF) == N * 2 * 2 * S * S * 2 and os.path.getsize(YF) == N * S * S, 'size mismatch'
for k, s in enumerate(samples): s['idx'] = k
json.dump(dict(N=N, shape_X=[N, 2, 2, S, S], order='[post(event), pre] x [VV,VH] dB', tiles_used=ntiles, tiles_catalog=len(cat),
               skipped=skipped, offsets=OFFS, samples=samples), open(f'{OUT}/meta.json', 'w'))
open(f'{OUT}/DONE', 'w').write('ok')
print('DONE', split, 'tiles', ntiles, 'of', len(cat), 'crops', N, 'skipped', len(skipped))
