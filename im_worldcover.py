import rasterio, numpy as np, json, sys, time, os
from rasterio.warp import reproject, Resampling
from rasterio.enums import Resampling as RS
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '5'); os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '2'); os.environ.setdefault('CPL_VSIL_CURL_ALLOWED_EXTENSIONS', '.tif')
R = 'dataset/ImpactMesh-Flood/'; ids = json.load(open('cache_im/test_ids.json')); N = int(sys.argv[1]) if len(sys.argv) > 1 else len(ids)
import pandas as pd; M = pd.read_csv('im_meta.csv').set_index('id')
def tile(lat, lon):
    la = int(np.floor(lat / 3) * 3); lo = int(np.floor(lon / 3) * 3)
    return f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map.tif"
srcs = {}
def get(u):
    if u not in srcs: srcs[u] = rasterio.open(u)
    return srcs[u]
def one(i):
    n = ids[i]; la, lo = M.loc[n, 'lat'], M.loc[n, 'lon']
    with rasterio.open(R + 'data/MASK/' + n + '_annotation_flood.tif') as m: tr, crs = m.transform, m.crs
    out = np.zeros((256, 256), np.uint8)
    for k in range(3):
        try:
            reproject(rasterio.band(get(tile(la, lo)), 1), out, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest); return i, out
        except Exception as e: err = e; time.sleep(2)
    return i, None
t0 = time.time(); WC = np.zeros((N, 256, 256), np.uint8); bad = []
with ThreadPoolExecutor(1) as ex:
    for k, (i, o) in enumerate(ex.map(one, range(N))):
        if o is None: bad.append(i)
        else: WC[i] = o
        if k % 200 == 0: print(k, N, round(time.time() - t0), 's', flush=True)
print('failed', len(bad), 'crop share', (WC == 40).mean().round(3), 'unique', np.unique(WC)[:12], round(time.time() - t0), 's')
if N == len(ids): np.save('cache_im/test_WC.npy', WC); json.dump(bad, open('cache_im/test_WC_bad.json', 'w'))
