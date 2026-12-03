"""Build 5 event-grouped CV folds over all 43 Kuro Siwo test_GRD events.

Each event goes to exactly one test fold. Folds are balanced on
(a) number of chips with valid_frac >= 0.5, (b) total flood-pixel share
(sum of pflood*valid_frac/100 over valid chips), and as far as possible
(c) geography: a rough region per event derived from bounds_3857 centroids
(standard EPSG:3857 -> lon/lat formula, no network); same-region events are
kept in one fold when balance allows. For each fold, 5 validation events are
chosen from the remaining events (event-disjoint from that fold's test
events), balanced the same way; training = the rest.

Deterministic: seeded random restarts + greedy balancing, seed 0.
Writes cache_ks/test_GRD/cv_folds.json and prints a table.
Run:  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 .venv/Scripts/python.exe -W ignore ks_cv_folds.py
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
META = f'{ROOT}/cache_ks/test_GRD/meta.json'
OUT = f'{ROOT}/cache_ks/test_GRD/cv_folds.json'
N_FOLDS, N_VAL, SEED = 5, 5, 0
N_RESTARTS = 200
LAMBDA_REGION = 0.15  # weight of region-split penalty vs balance terms

meta = json.load(open(META))
samples = meta['samples']

# ---------------- per-event stats ----------------
ev_stats = {}
for s in samples:
    a = s['actid']
    st = ev_stats.setdefault(a, {'chips': 0, 'flood': 0.0, 'x': 0.0, 'y': 0.0, 'n': 0})
    if s['valid_frac'] >= 0.5:
        st['chips'] += 1
        st['flood'] += s['pflood'] * s['valid_frac'] / 100.0
        x = (s['bounds_3857'][0] + s['bounds_3857'][2]) / 2.0
        y = (s['bounds_3857'][1] + s['bounds_3857'][3]) / 2.0
        st['x'] += x
        st['y'] += y
        st['n'] += 1

acts = sorted(ev_stats)
assert len(acts) == 43, len(acts)

# rough region per event: EPSG:3857 centroid -> lon/lat (standard formula)
lonlat = {}
for a in acts:
    st = ev_stats[a]
    x, y = st['x'] / max(st['n'], 1), st['y'] / max(st['n'], 1)
    lon = x / 6378137.0 * (180.0 / math.pi)
    lat = (2.0 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2.0) * (180.0 / math.pi)
    lonlat[a] = (lon, lat)

LL = np.array([lonlat[a] for a in acts])


def kmeans_lab(X, k, seed, iters=200):
    """Deterministic k-means; region ids remapped so they are ordered by lat (S->N), then lon."""
    rng = np.random.RandomState(seed)
    C = X[rng.permutation(len(X))[:k]].copy()
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    cents = [X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)]
    order = np.lexsort(([c[0] for c in cents], [c[1] for c in cents]))
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return remap[lab], cents


region_lab, reg_cents = kmeans_lab(LL, 8, SEED)
regions = {a: f'r{region_lab[i]}' for i, a in enumerate(acts)}
reg_desc = {}
for i, a in enumerate(acts):
    reg_desc.setdefault(f'r{region_lab[i]}', []).append(lonlat[a])

# region penalty bookkeeping: region chip share of the total
tot_chips = sum(ev_stats[a]['chips'] for a in acts)
reg_share = {}
for a in acts:
    reg_share[regions[a]] = reg_share.get(regions[a], 0.0) + ev_stats[a]['chips']
reg_share = {r: v / tot_chips for r, v in reg_share.items()}

chips = np.array([ev_stats[a]['chips'] for a in acts], float)
flood = np.array([ev_stats[a]['flood'] for a in acts], float)
rshare = np.array([reg_share[regions[a]] for a in acts])
rid = region_lab.copy()


def test_objective(assign):
    """Lower is better. Chip + flood balance, plus a penalty for splitting a region."""
    cf = np.array([chips[assign == f].sum() for f in range(N_FOLDS)])
    sf = np.array([flood[assign == f].sum() for f in range(N_FOLDS)])
    bal = ((cf / cf.mean() - 1) ** 2).sum() + ((sf / max(sf.mean(), 1e-9) - 1) ** 2).sum()
    pen = 0.0
    for r in np.unique(rid):
        m = rid == r
        pen += (len(np.unique(assign[m])) - 1) * rshare[m].sum()
    return bal + LAMBDA_REGION * pen


def greedy(assign0):
    """Repeatedly apply the single event move that most lowers the objective."""
    assign = assign0.copy()
    cur = test_objective(assign)
    while True:
        best_v, best_a = cur, None
        for i in range(len(acts)):
            for f in range(N_FOLDS):
                if assign[i] == f:
                    continue
                a2 = assign.copy()
                a2[i] = f
                v = test_objective(a2)
                if v < best_v - 1e-12:
                    best_v, best_a = v, a2
        if best_a is None:
            return assign, cur
        assign, cur = best_a, best_v


# random restarts, fully deterministic (seed 0)
best_assign, best_obj = None, np.inf
for restart in range(N_RESTARTS):
    rng = np.random.RandomState(SEED * 1000 + restart)
    a1, v = greedy(rng.randint(0, N_FOLDS, len(acts)))
    if v < best_obj - 1e-12:
        best_assign, best_obj = a1, v

# also seed with a balanced round-robin start (chip-descending order)
order0 = np.argsort(-chips, kind='stable')
start = np.zeros(len(acts), int)
load = np.zeros(N_FOLDS)
for i in order0:
    f = int(np.argmin(load))
    start[i] = f
    load[f] += chips[i]
a1, v = greedy(start)
if v < best_obj - 1e-12:
    best_assign, best_obj = a1, v

assert len(np.unique(best_assign)) == N_FOLDS

# ---------------- per-fold validation-event selection (event-disjoint) ----------------
folds = {}
for f in range(N_FOLDS):
    test_a = [acts[i] for i in range(len(acts)) if best_assign[i] == f]
    rest_a = [acts[i] for i in range(len(acts)) if best_assign[i] != f]
    rest_idx = [acts.index(x) for x in rest_a]
    c_rest, f_rest = chips[rest_idx], flood[rest_idx]

    def val_obj(sel):
        c, s = c_rest[sel].sum(), f_rest[sel].sum()
        tc, ts = max(c_rest.sum() / N_VAL, 1e-9), max(f_rest.sum() / N_VAL, 1e-9)
        return ((c / tc - 1) ** 2) + ((s / ts - 1) ** 2)

    best_v, best_sel = np.inf, None
    for restart in range(N_RESTARTS):
        r2 = np.random.RandomState(SEED * 1000 + restart)
        cur = sorted(r2.choice(len(rest_idx), N_VAL, replace=False).tolist())
        cur_v = val_obj(cur)
        while True:
            improved = False
            for j in list(cur):
                for k2 in range(len(rest_idx)):
                    cand = sorted([x for x in cur if x != j] + [k2])
                    if len(cand) != N_VAL or len(set(cand)) != N_VAL:
                        continue
                    v2 = val_obj(cand)
                    if v2 < cur_v - 1e-12:
                        cur, cur_v = cand, v2
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        assert len(cur) == N_VAL
        if cur_v < best_v - 1e-12:
            best_v, best_sel = cur_v, cur
    val_a = [rest_a[i] for i in best_sel]
    train_a = sorted(x for x in rest_a if x not in val_a)
    folds[f] = {'test': sorted(test_a), 'val': sorted(val_a), 'train': train_a}

# ---------------- report + JSON ----------------
all_chips = {a: ev_stats[a]['chips'] for a in acts}
tot = sum(all_chips.values())
tot_flood = float(flood.sum())
rows = []
for f in range(N_FOLDS):
    tc = sum(all_chips[a] for a in folds[f]['test'])
    tf = sum(ev_stats[a]['flood'] for a in folds[f]['test'])
    vc = sum(all_chips[a] for a in folds[f]['val'])
    vf = sum(ev_stats[a]['flood'] for a in folds[f]['val'])
    nc = sum(all_chips[a] for a in folds[f]['train'])
    nf = sum(ev_stats[a]['flood'] for a in folds[f]['train'])
    regs_t = sorted({regions[a] for a in folds[f]['test']})
    rows.append((f, folds[f]['test'], folds[f]['val'], tc, vc, nc, tf, vf, nf, regs_t))

tc_all = [r[3] for r in rows]
tf_all = [r[6] for r in rows]
dom = [(a, all_chips[a]) for a in acts if all_chips[a] > 0.20 * tot]

print(f'total valid chips (valid_frac>=0.5): {tot}   events: {len(acts)}   total flood share: {tot_flood:.1f}')
print()
hdr = (f"{'fold':>4} {'test ev':>7} {'test chips':>10} {'test flood':>11} | {'val chips':>9} {'val flood':>9} | "
       f"{'tr chips':>9} {'tr flood':>10} | regions(test)")
print(hdr)
print('-' * len(hdr))
for r in rows:
    print(f"{r[0]:>4} {len(r[1]):>7} {r[3]:>10} {r[6]:>11.1f} | {r[4]:>9} {r[7]:>9.1f} | "
          f"{r[5]:>9} {r[8]:>10.1f} | {','.join(r[9])}")
print()
print(f'test-chip counts per fold: {tc_all}   imbalance max/min = {max(tc_all) / max(min(tc_all), 1):.3f}')
print(f'test-flood share per fold: {[round(x, 1) for x in tf_all]}   imbalance max/min = {max(tf_all) / max(min(tf_all), 1e-9):.3f}')
print()
print('regions (k-means on centroid lon/lat, seed 0):')
for r in sorted(reg_desc, key=lambda x: int(x[1:])):
    j = int(r[1:])
    inside = ', '.join(f'({la:.1f}N,{abs(lo):.0f}{"E" if lo >= 0 else "W"})' for lo, la in sorted((lonlat[a][1], lonlat[a][0]) for a in acts if regions[a] == r))
    evs = [a for a in acts if regions[a] == r]
    clon, clat = reg_cents[j]
    print(f'  {r}  centroid=({clat:.1f}N,{abs(clon):.0f}{"E" if clon >= 0 else "W"}): {inside}   events={evs}')
print()
print('fold assignment (event -> test fold):')
for f in range(N_FOLDS):
    tc = {a: all_chips[a] for a in folds[f]['test']}
    print(f'  fold {f} test ({rows[f][3]} chips): {folds[f]["test"]}  chips={tc}')
print()
print(f'events with >20% of all chips: {[(a, f"{100.0 * c / tot:.1f}%") for a, c in dom] if dom else "none"}')

out = {
    'seed': SEED,
    'n_folds': N_FOLDS,
    'region_of': regions,
    'region_centroids': {f'r{j}': [round(float(reg_cents[j][0]), 3), round(float(reg_cents[j][1]), 3)] for j in range(8)},
    'folds': {str(f): {'test': folds[f]['test'], 'val': folds[f]['val'], 'train': folds[f]['train']} for f in range(N_FOLDS)},
    'per_fold_stats': {
        str(f): {
            'test_events': len(rows[f][1]), 'test_chips': rows[f][3], 'test_flood_share': round(rows[f][6], 2),
            'val_events': len(rows[f][2]), 'val_chips': rows[f][4], 'val_flood_share': round(rows[f][7], 2),
            'train_chips': rows[f][5], 'train_flood_share': round(rows[f][8], 2),
        } for f in range(N_FOLDS)
    },
    'imbalance': {
        'test_chips_max_min': round(max(tc_all) / max(min(tc_all), 1), 4),
        'test_flood_max_min': round(max(tf_all) / max(min(tf_all), 1e-9), 4),
    },
    'dominant_events': {str(a): {'chips': c, 'frac_of_total': round(c / tot, 4)} for a, c in dom},
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, 'w'), indent=1)
print(f'\nwrote {OUT}')
