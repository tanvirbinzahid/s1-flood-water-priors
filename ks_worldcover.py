"""ESA WorldCover 2021 (v200) for every Kuro Siwo chip, plus an alignment check against the expert permanent-water label.

1. collect the 3x3-degree WorldCover tiles touched by any chip (cache_ks/*/meta.json bounds, EPSG:3857), download each
   once to dataset/wc/<tile>.tif (shared with the ImpactMesh/MMFlood work);
2. for each chip, nearest-neighbour reproject every touching tile into the chip grid (224x224 over bounds_3857);
3. save cache_ks/<split>/WC.u8 (raw uint8 memmap, (N,224,224); 0 = no data);
4. alignment check: IoU between WorldCover class 80 and label==1 for the chip as stored and for flipped/transposed
   versions; the stored orientation must win clearly, otherwise the cache grid is misread.
Usage: python ks_worldcover.py train_GRD test_GRD
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

WCDIR = 'dataset/wc'; os.makedirs(WCDIR, exist_ok=True)
to_ll = Transformer.from_crs(3857, 4326, always_xy=True)


def tname(la, lo):
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def tiles_for(b):
    out = set()
    for x in (b[0], b[2]):
        for y in (b[1], b[3]):
            lo, la = to_ll.transform(x, y)
            out.add(tname(int(np.floor(la / 3) * 3), int(np.floor(lo / 3) * 3)))
    return out


def fetch(t):
    p = f'{WCDIR}/{t}.tif'
    if os.path.exists(p) and os.path.getsize(p) > 1000:
        return p
    u = f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif'
    for k in range(5):
        try:
            urllib.request.urlretrieve(u, p + '.part'); os.replace(p + '.part', p); return p
        except Exception as e:
            if '404' in str(e) or 'Not Found' in str(e):
                return None                                            # open ocean: no tile
            print('  retry', t, e, flush=True); time.sleep(10)
    return None


for split in sys.argv[1:] or ['train_GRD', 'test_GRD']:
    D = f'cache_ks/{split}'; M = json.load(open(f'{D}/meta.json')); S = M['samples']; N = M['N']
    chip_tiles = [tiles_for(s['bounds_3857']) for s in S]
    need = sorted(set().union(*chip_tiles)); t0 = time.time()
    paths = {t: fetch(t) for t in need}
    print(f'{split}: {N} chips, {len(need)} tiles ({sum(p is None for p in paths.values())} missing/ocean), '
          f'{time.time()-t0:.0f}s', flush=True)
    srcs = {t: rasterio.open(p) for t, p in paths.items() if p}
    WC = np.memmap(f'{D}/WC.u8', np.uint8, 'w+', shape=(N, 224, 224))
    for i, s in enumerate(S):
        out = np.zeros((224, 224), np.uint8); tr = from_bounds(*s['bounds_3857'], 224, 224)
        for t in chip_tiles[i]:
            if t in srcs:
                reproject(rasterio.band(srcs[t], 1), out, dst_transform=tr, dst_crs='EPSG:3857', src_nodata=0,
                          dst_nodata=0, init_dest_nodata=False, resampling=Resampling.nearest)
        WC[i] = out
        if i % 5000 == 0:
            print(f'  {i}/{N} {time.time()-t0:.0f}s', flush=True)
    WC.flush()

    # alignment check on chips that contain labelled permanent water
    Y = np.memmap(f'{D}/Y.i8', np.int8, 'r', shape=(N, 224, 224))
    idx = [i for i in range(N) if S[i]['pwater'] > 5][:3000]
    ops = {'as stored': lambda a: a, 'flip rows': lambda a: a[::-1], 'flip cols': lambda a: a[:, ::-1], 'transpose': lambda a: a.T}
    for nm, op in ops.items():
        I = U = 0
        for i in idx:
            w = op(np.asarray(WC[i])) == 80; y = np.asarray(Y[i]); v = y >= 0; p = y == 1
            I += (w & p & v).sum(); U += ((w | p) & v).sum()
        print(f'  alignment {nm:10s}: IoU(WorldCover water, permanent label) = {I / max(U, 1):.3f} over {len(idx)} chips')
    cov = float(np.mean([np.asarray(WC[i]).astype(bool).mean() for i in range(0, N, 25)]))
    print(f'DONE {split}: WorldCover coverage {cov:.3f}', flush=True)
