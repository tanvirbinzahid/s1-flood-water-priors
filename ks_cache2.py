"""Stream Kuro Siwo labelled GRD webdataset shards into memory-mapped arrays (RAM-lean, single pass per shard).

Output in cache_ks/<split>/:
  X.f16  raw float16 memmap, shape (N, 3, 2, 224, 224): image order [event(flood), pre1(sec1), pre2(sec2)], bands [VV, VH], dB
  Y.i8   raw int8 memmap, shape (N, 224, 224): 0 no water, 1 permanent water, 2 flood, -1 invalid (valid_mask==0 or no data)
  meta.json  list of per-sample dicts (key, shard, actid, aoiid, bounds_3857, pwater, pflood, flood_date, dates) + N
dB = 10*log10(linear power); linear values <= 0 (no data) are marked invalid in Y and set to -30 dB in X.
Usage: python ks_cache.py train_GRD|test_GRD
"""
import io
import json
import os
import re
import sys
import tarfile
import time

import numpy as np

split = sys.argv[1]
SRC = f'dataset/kurosiwo/{split}'; OUT = f'cache_ks/{split}'; os.makedirs(OUT, exist_ok=True)
shards = sorted(f for f in os.listdir(SRC) if f.endswith('.tar'))
IMG = [('flood_vv', 0, 0), ('flood_vh', 0, 1), ('sec1_vv', 1, 0), ('sec1_vh', 1, 1), ('sec2_vv', 2, 0), ('sec2_vh', 2, 1)]
XB, YB = 3 * 2 * 224 * 224 * 2, 224 * 224
# Plain appended writes + per-shard checkpoint (a 41 GB writable memmap filled RAM with dirty pages and froze the desktop).
PROG = f'{OUT}/progress.json'
if os.path.exists(f'{OUT}/meta.json') and not os.path.exists(PROG):
    print('already complete', OUT); raise SystemExit
st = json.load(open(PROG)) if os.path.exists(PROG) else dict(done=[], meta=[])
meta = st['meta']; n = len(meta)
for f, b in (('X.f16', XB), ('Y.i8', YB)):            # drop any partial shard written after the last checkpoint
    if os.path.exists(f'{OUT}/{f}'):
        os.truncate(f'{OUT}/{f}', n * b)
fx = open(f'{OUT}/X.f16', 'ab'); fy = open(f'{OUT}/Y.i8', 'ab'); t0 = time.time()


def flush(key, d, shard):
    global n
    need = [k for k, _, _ in IMG] + ['mask', 'valid_mask', 'info']
    if any(k not in d for k in need):
        print('  incomplete sample', shard, key, sorted(d)); return
    valid = d['valid_mask'][0] > 0; x = np.empty((3, 2, 224, 224), np.float16)
    for k, t, b in IMG:
        a = d[k][0]; valid &= np.isfinite(a) & (a > 0)
        x[t, b] = 10 * np.log10(np.clip(np.nan_to_num(a, nan=1e-3), 1e-3, None))
    y = d['mask'][0].astype(np.int8); y[~valid] = -1
    fx.write(x.tobytes()); fy.write(y.tobytes())
    info = d['info']; g = [float(v) for v in re.findall(r'-?\d+\.?\d*', info['geom'])]
    xs, ys = g[0::2], g[1::2]
    meta.append(dict(key=key, shard=shard, actid=info['actid'], aoiid=info['aoiid'], grid_id=info['grid_id'],
                     bounds_3857=[min(xs), min(ys), max(xs), max(ys)], pwater=info['pwater'], pflood=info['pflood'],
                     flood_date=info['flood_date'], valid_frac=float(valid.mean()),
                     dates={s: v['source_date'] for s, v in info['sources'].items()}))
    n += 1


for sh in shards:
    if sh in st['done']:
        continue
    cur, d = None, {}
    with tarfile.open(f'{SRC}/{sh}', 'r|') as tf:                     # sequential stream, no seeking
        for m in tf:
            if not m.isfile():
                continue
            key, field = m.name.split('.', 1); field = field.rsplit('.', 1)[0]
            if key != cur:
                if cur is not None:
                    flush(cur, d, sh)
                cur, d = key, {}
            raw = tf.extractfile(m).read()
            d[field] = json.loads(raw) if field == 'info' else np.load(io.BytesIO(raw))
        if cur is not None:
            flush(cur, d, sh)
    fx.flush(); fy.flush(); os.fsync(fx.fileno()); os.fsync(fy.fileno())
    st['done'].append(sh); json.dump(st, open(PROG + '.tmp', 'w')); os.replace(PROG + '.tmp', PROG)
    print(f'{sh}: total {n} samples, {time.time()-t0:.0f}s', flush=True)

fx.close(); fy.close()
assert os.path.getsize(f'{OUT}/X.f16') == n * XB and os.path.getsize(f'{OUT}/Y.i8') == n * YB
json.dump(dict(N=n, shape_X=[n, 3, 2, 224, 224], order='event,pre1,pre2 x VV,VH (dB)', samples=meta), open(f'{OUT}/meta.json', 'w'))
os.remove(PROG)
ev = sorted({m['actid'] for m in meta})
print(f'DONE {split}: {n} samples, {len(ev)} events {ev}, {time.time()-t0:.0f}s')
