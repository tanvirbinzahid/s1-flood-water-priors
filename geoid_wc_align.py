"""Align ESA WorldCover v200 (2021, 10 m) to every GEOID-Flood cache crop -> cache_geoid/<split>/WC.u8 (N,224,224) uint8.
Per source tile (1024^2) the WC map is warped (nearest neighbour, rasterio.warp.reproject) onto the tile's own UTM 10 m grid
(crop affine/crs stored in meta.json), then cut into the same 224 crops. 0 = no WorldCover coverage (ocean tile missing on S3).
Class 80 = permanent water. Resumable (appends per tile; truncates to last complete tile).
usage: python geoid_wc_align.py <split>   (waits for meta.json and for needed WC tiles to be downloaded)
"""
import os, sys, json, time, math
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import Affine
from pyproj import Transformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geoid_wc_download import name, D

split = sys.argv[1]; OUT = f'./cache_geoid/{split}'; S = 224
while not os.path.exists(f'{OUT}/meta.json'): time.sleep(60)
M = json.load(open(f'{OUT}/meta.json')); smp = M['samples']; N = M['N']
missing = set(open(D + 'missing.txt').read().split()) if os.path.exists(D + 'missing.txt') else set()
# group consecutive crops by tile
groups = []; 
for i, s in enumerate(smp):
    if groups and groups[-1][0] == s['tile']: groups[-1][2].append(i)
    else: groups.append((s['tile'], s['crs'], [i]))
FN = f'{OUT}/WC.u8'
have = os.path.getsize(FN) // (S * S) if os.path.exists(FN) else 0
start = 0; acc = 0
for gi, g in enumerate(groups):
    if acc + len(g[2]) <= have: acc += len(g[2]); start = gi + 1
    else: break
with open(FN, 'r+b' if os.path.exists(FN) else 'wb') as f: f.truncate(acc * S * S)
f = open(FN, 'ab'); stats = dict(zero=0, water=0, px=0, tiles_nowc=0); tf = {}
for gi in range(start, len(groups)):
    key, crs, idx = groups[gi]; s0 = smp[idx[0]]; a, b, c, d_, e, ff = s0['affine']
    tr = Affine(a, b, c - a * s0['col'], d_, e, ff - e * s0['row'])       # tile origin (b=d=0)
    if crs not in tf: tf[crs] = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    xs = [tr.c, tr.c + 1024 * a]; ys = [tr.f, tr.f + 1024 * e]
    lon, lat = tf[crs].transform([xs[0], xs[1], xs[0], xs[1]], [ys[0], ys[0], ys[1], ys[1]])
    names = {name(la, lo) for la in range(3 * math.floor(min(lat) / 3), 3 * math.floor(max(lat) / 3) + 1, 3)
             for lo in range(3 * math.floor(min(lon) / 3), 3 * math.floor(max(lon) / 3) + 1, 3)}
    tile = np.zeros((1024, 1024), np.uint8)
    for t in sorted(names):
        fn = D + f'ESA_WorldCover_10m_2021_v200_{t}_Map.tif'
        while not os.path.exists(fn) and t not in missing:
            time.sleep(30); missing = set(open(D + 'missing.txt').read().split()) if os.path.exists(D + 'missing.txt') else set()
        if not os.path.exists(fn): continue
        tmp = np.zeros((1024, 1024), np.uint8)
        with rasterio.open(fn) as ds:
            reproject(rasterio.band(ds, 1), tmp, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest, dst_nodata=0)
        tile = np.where(tile == 0, tmp, tile)
    if not tile.any(): stats['tiles_nowc'] += 1
    for i in idx:
        s = smp[i]; f.write(np.ascontiguousarray(tile[s['row']:s['row'] + S, s['col']:s['col'] + S]).tobytes())
    f.flush()
    if gi % 100 == 0: print(split, gi, '/', len(groups), flush=True)
f.close()
assert os.path.getsize(FN) == N * S * S
open(f'{OUT}/WC_DONE', 'w').write(json.dumps(stats))
print('WC DONE', split, N, stats)
