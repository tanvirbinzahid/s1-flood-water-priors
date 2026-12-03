"""Download Kuro Siwo labelled GRD shards (train first, then test) by exact filename, with resume.

Files land in dataset/kurosiwo/<split>/shard-NNNNN.tar. HF cache lives on T: (HF_HOME) so C: stays clean.
Prints MB/s per shard. Already-complete shards (size matches the Hub) are skipped.
"""
import json
import os
import sys
import time

os.environ.setdefault('HF_HOME', './.hf_cache')
from huggingface_hub import HfApi, hf_hub_download

REPO = 'orion-ai-lab/Kuro-Siwo-Webdataset'
DEST = 'dataset/kurosiwo'
splits = sys.argv[1:] or ['train_GRD', 'test_GRD']

api = HfApi()
info = {f.path: f.size for f in api.list_repo_tree(REPO, repo_type='dataset', recursive=True) if hasattr(f, 'size')}


def fetch(p):
    local = os.path.join(DEST, p)
    if os.path.exists(local) and os.path.getsize(local) == info[p]:
        return f'  skip (complete) {p}'
    t0 = time.time()
    for attempt in range(6):
        try:
            hf_hub_download(REPO, p, repo_type='dataset', local_dir=DEST)
            break
        except Exception as e:  # network hiccup: retry, partial files resume
            print(f'  retry {attempt+1} {p}: {type(e).__name__}: {str(e)[:120]}', flush=True); time.sleep(30)
    dt = time.time() - t0
    ok = os.path.exists(local) and os.path.getsize(local) == info[p]
    return f'  {"OK " if ok else "BAD"} {p} {info[p]/1e9:.2f} GB in {dt/60:.1f} min ({info[p]/1e6/max(dt,1):.1f} MB/s)'


from concurrent.futures import ThreadPoolExecutor
WORKERS = int(os.environ.get('KS_WORKERS', '4'))
for sp in splits:
    files = sorted(p for p in info if p.startswith(sp + '/') and p.endswith('.tar'))
    tot = sum(info[p] for p in files)
    print(f'{sp}: {len(files)} shards, {tot/1e9:.1f} GB, {WORKERS} parallel', flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for msg in ex.map(fetch, files):
            print(msg, flush=True)
print('KS_DOWNLOAD_DONE', flush=True)
