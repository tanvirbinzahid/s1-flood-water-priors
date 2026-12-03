"""Download ESA WorldCover 2021 v200 10 m map tiles needed by GEOID-Flood tiles (resumable, parallel, no auth).
Tiles needed = 3x3 deg cells intersecting any valid catalog tile footprint (EPSG:4326 geometry in tile_catalog.parquet).
Missing on S3 (404) = no WorldCover tile there (ocean/ice): recorded in worldcover_v200/missing.txt.
usage: python geoid_wc_download.py [workers=3]
"""
import os, sys, math, urllib.request, urllib.error, json, time
import pandas as pd
from shapely import wkb
from concurrent.futures import ThreadPoolExecutor
R = './dataset/geoid_flood/v1.0/'; D = './dataset/worldcover_v200/'; os.makedirs(D, exist_ok=True)
URL = 'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif'

def name(lat0, lon0):
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"

def tiles_for(bounds):
    x0, y0, x1, y1 = bounds
    return {name(la, lo) for la in range(3 * math.floor(y0 / 3), 3 * math.floor(y1 / 3) + 1, 3)
            for lo in range(3 * math.floor(x0 / 3), 3 * math.floor(x1 / 3) + 1, 3)}

if __name__ == '__main__':
    need = {}
    for tree in ('geoid-flood', 'geoid-flood-heldout'):
        c = pd.read_parquet(R + tree + '/tile_catalog.parquet'); c = c[c.is_valid]
        for g in c.geometry:
            for t in tiles_for(wkb.loads(g).bounds): need[t] = need.get(t, 0) + 1
    names = sorted(need); print(len(names), 'WorldCover tiles needed', flush=True)
    json.dump(need, open(D + 'needed_tiles.json', 'w'))
    missing = set(open(D + 'missing.txt').read().split()) if os.path.exists(D + 'missing.txt') else set()

    def get(t):
        fn = D + f'ESA_WorldCover_10m_2021_v200_{t}_Map.tif'
        if os.path.exists(fn) or t in missing: return t, 'have'
        for k in range(4):
            try:
                tmp = fn + '.part'
                with urllib.request.urlopen(URL.format(t), timeout=120) as r, open(tmp, 'wb') as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        f.write(b)
                os.replace(tmp, fn); return t, 'ok'
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    open(D + 'missing.txt', 'a').write(t + '\n'); return t, 'missing'
            except Exception as e:
                time.sleep(5)
        return t, 'FAILED'
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with ThreadPoolExecutor(nw) as ex:
        for i, (t, s) in enumerate(ex.map(get, names)): print(i + 1, len(names), t, s, flush=True)
    print('DOWNLOAD DONE')
