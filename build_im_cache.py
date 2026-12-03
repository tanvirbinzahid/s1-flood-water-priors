import zarr, numpy as np, rasterio, os, sys, json, time
from concurrent.futures import ThreadPoolExecutor
R = 'dataset/ImpactMesh-Flood/'; os.makedirs('cache_im', exist_ok=True)
def ids(f): return [l.strip() for l in open(R + 'split/impactmesh_flood_' + f + '.txt')]
def one(n):
    st = zarr.storage.ZipStore(R + 'data/S1RTC/' + n + '_S1RTC.zarr.zip', mode='r')
    g = zarr.open_group(st, mode='r', zarr_format=2); b = g['bands'][:].astype('float32'); dm = g['data_mask'][:]; st.close()
    with rasterio.open(R + 'data/MASK/' + n + '_annotation_flood.tif') as r: y = r.read(1)
    return b, dm, y
def build(name, lst):
    N = len(lst); X = np.zeros((N, 4, 2, 256, 256), np.float16); Y = np.zeros((N, 256, 256), np.int8); OK = np.zeros(N, bool)
    def job(i):
        b, dm, y = one(lst[i]); b = np.nan_to_num(b, nan=-30.0); X[i] = np.clip(b, -40, 10).astype(np.float16); Y[i] = y; OK[i] = bool(dm.all())
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex: list(ex.map(job, range(N)))
    np.save(f'cache_im/{name}_X.npy', X); np.save(f'cache_im/{name}_Y.npy', Y); np.save(f'cache_im/{name}_ok.npy', OK)
    json.dump(lst, open(f'cache_im/{name}_ids.json', 'w')); print(name, N, 'ok-all-4-steps', int(OK.sum()), round(time.time() - t0), 's', flush=True)
    return X, Y
rng = np.random.RandomState(0)
te = ids('test'); ho = set(ids('test_holdout')); tr = ids('train'); va = ids('val')
build('test', te)
build('val', list(rng.choice(va, 400, replace=False)))
X, Y = build('trainpool', list(rng.choice(tr, 2500, replace=False)))
# which time step does the mask match? mean VH (dB) in water vs non-water per step, train pool
w = (Y == 1) | (Y == 2); v = Y != -1
for t in range(4):
    vh = X[:, t, 1].astype('float32'); print('step', t, 'VH water %.2f  land %.2f  gap %.2f' % (vh[w].mean(), vh[(~w) & v].mean(), vh[(~w) & v].mean() - vh[w].mean()))
print('label share: water', w[v].mean().round(3), 'perm', (Y == 1)[v].mean().round(3), 'flood', (Y == 2)[v].mean().round(3), 'ignore', (~v).mean().round(3))
