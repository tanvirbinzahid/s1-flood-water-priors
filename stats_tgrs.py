import json, glob, os, numpy as np
R = "."
EV = ['321', '561', '445', '562', '411', '1111002', '277', '1111007', '205', '1111013']
B = 10000


def load(d, tag, arm, key):
    """returns counts array [seed, event, 2(flood,water), 3] and pooled dict"""
    fs = sorted(glob.glob(f"{R}/{d}/{tag}_{arm}_*_s*.json"),
                key=lambda f: int(f.rsplit('_s', 1)[1][:-5]))
    C, P = [], []
    for f in fs:
        j = json.load(open(f))
        pe = j['per_event']
        C.append([[pe[e][key]['flood'] for e in EV], [pe[e][key]['water'] for e in EV]])
        P.append(j['test' if key == 'base' else 'test_sup'])
    if not fs:
        return None
    seeds = [int(f.rsplit('_s', 1)[1][:-5]) for f in fs]
    return dict(C=np.array(C, float).transpose(0, 2, 1, 3), seeds=seeds, P=P)  # [S,E,2,3]


def iou(c):
    return c[..., 0] / c[..., 0:3].sum(-1)


def pooled(C, ch):  # C [S,E,2,3] -> per-seed pooled iou
    return iou(C[:, :, ch].sum(1))


def macro(C, ch):
    return iou(C[:, :, ch]).mean(1)


def ms(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def contrast(A, Bs):
    sh = sorted(set(A['seeds']) & set(Bs['seeds']))   # pair on shared seeds (results_ks_full later gained seeds 3-4 for ev/evwc only)
    if sh != A['seeds'] or sh != Bs['seeds']:
        A = dict(A, C=A['C'][[A['seeds'].index(s) for s in sh]], seeds=sh)
        Bs = dict(Bs, C=Bs['C'][[Bs['seeds'].index(s) for s in sh]], seeds=sh)
    ns = A['C'].shape[0]
    rng = np.random.default_rng(0)
    dp, dm, dw = [], [], []
    for _ in range(B):
        s = rng.integers(0, ns, ns)
        e = rng.integers(0, len(EV), len(EV))
        a = A['C'][s][:, e]; b = Bs['C'][s][:, e]
        dp.append(pooled(a, 0).mean() - pooled(b, 0).mean())
        dm.append(macro(a, 0).mean() - macro(b, 0).mean())
        dw.append(pooled(a, 1).mean() - pooled(b, 1).mean())
    ev_d = iou(A['C'][:, :, 0]).mean(0) - iou(Bs['C'][:, :, 0]).mean(0)  # per event
    dpt = pooled(A['C'], 0) - pooled(Bs['C'], 0)
    dmt = macro(A['C'], 0) - macro(Bs['C'], 0)
    dwt = pooled(A['C'], 1) - pooled(Bs['C'], 1)
    return dict(
        pooled_diff=float(dpt.mean()), pooled_diff_ci95=ci(dp),
        macro_diff=float(dmt.mean()), macro_diff_ci95=ci(dm),
        water_pooled_diff=float(dwt.mean()), water_pooled_diff_ci95=ci(dw),
        share_events_improved=float((ev_d >= 0).mean()), reliability_R=float((ev_d >= 0).sum() / 10),
        worst_event_change=float(ev_d.min()), p10_event_change=float(np.percentile(ev_d, 10)),
        event_deltas=dict(zip(EV, map(float, ev_d))), n_seeds=len(A['seeds']))


# (name, dir, tag, arm, key, baseline name)
SPECS = []
for a in ['ev', 'evwc', 'evrand', 'evpre', 'evprewc']:
    SPECS.append((a, 'results_ks', 'ks_moco', a, 'base', 'ev'))
SPECS.append(('ev+sup', 'results_ks', 'ks_moco', 'ev', 'sup', 'ev'))
SPECS.append(('evpre+sup', 'results_ks', 'ks_moco', 'evpre', 'sup', 'ev'))
for a in ['ev', 'evprem', 'evoracle']:
    SPECS.append((f'g8_{a}', 'results_ks_g8', 'ks_moco', a, 'base', 'g8_ev'))
SPECS.append(('g8_ev+sup', 'results_ks_g8', 'ks_moco', 'ev', 'sup', 'g8_ev'))
SPECS.append(('g8_evprem+sup', 'results_ks_g8', 'ks_moco', 'evprem', 'sup', 'g8_ev'))
for a in ['ev', 'evpre']:
    SPECS.append((f'tm_{a}', 'results_tm', 'tm_tmbase', a, 'base', 'tm_ev'))
for a in ['ev', 'evwc', 'evpre']:
    SPECS.append((f'n1000_{a}', 'results_ks_n1000', 'ks_moco', a, 'base', 'n1000_ev'))
for a in ['ev', 'evwc', 'evpre2']:
    SPECS.append((f'full_{a}', 'results_ks_full', 'ks_moco', a, 'base', 'full_ev'))
# own-base contrasts for suppression
OWN = {'ev+sup': 'ev', 'evpre+sup': 'evpre', 'g8_ev+sup': 'g8_ev', 'g8_evprem+sup': 'g8_evprem'}

data = {}
for name, d, tag, arm, key, base in SPECS:
    # file suffix e.g. n212 / n1000 / nall
    fs = glob.glob(f"{R}/{d}/{tag}_{arm}_*_s0.json")
    suffix = os.path.basename(fs[0])[len(tag) + len(arm) + 2:].rsplit('_s0', 1)[0]
    pat = glob.glob(f"{R}/{d}/{tag}_{arm}_{suffix}_s*.json")
    C, P, seeds = [], [], []
    for f in sorted(pat, key=lambda f: int(f.rsplit('_s', 1)[1][:-5])):
        j = json.load(open(f)); pe = j['per_event']
        C.append([[pe[e][key]['flood'] for e in EV], [pe[e][key]['water'] for e in EV]])
        P.append(j['test' if key == 'base' else 'test_sup'])
        seeds.append(int(f.rsplit('_s', 1)[1][:-5]))
    data[name] = dict(C=np.array(C, float).transpose(0, 2, 1, 3), seeds=seeds, P=P, base=base)

out = {}
for name, D in data.items():
    C = D['C']
    r = dict(n_seeds=len(D['seeds']), seeds=D['seeds'],
             pooled_flood_json=ms([p['flood'] for p in D['P']]),
             pooled_flood_recomputed=ms(pooled(C, 0)),
             macro_flood=ms(macro(C, 0)),
             pooled_water=ms(pooled(C, 1)), baseline=D['base'])
    if name != D['base']:
        r['vs_baseline'] = contrast(D, data[D['base']])
    if name in OWN:
        r['vs_own_unsuppressed'] = contrast(D, data[OWN[name]])
    out[name] = r

json.dump(out, open(os.environ.get("STATS_TGRS_OUT", f"{R}/results_ks/stats_tgrs.json"), "w"), indent=1)

f = lambda x: f"{x:.3f}"
print(f"{'arm':14}{'n':>2} {'pooled':>13} {'macro':>13} | {'dPool [CI]':>24} {'dMacro [CI]':>24} {'R':>4} {'worst':>7} {'p10':>7} {'dWater':>7}")
for n, r in out.items():
    pf, mf = r['pooled_flood_json'], r['macro_flood']
    s = f"{n:14}{r['n_seeds']:>2} {f(pf['mean'])}±{f(pf['sd'])} {f(mf['mean'])}±{f(mf['sd'])} |"
    c = r.get('vs_baseline')
    if c:
        s += (f" {c['pooled_diff']:+.3f}[{c['pooled_diff_ci95'][0]:+.3f},{c['pooled_diff_ci95'][1]:+.3f}]"
              f" {c['macro_diff']:+.3f}[{c['macro_diff_ci95'][0]:+.3f},{c['macro_diff_ci95'][1]:+.3f}]"
              f" {c['reliability_R']:.1f} {c['worst_event_change']:+.3f} {c['p10_event_change']:+.3f} {c['water_pooled_diff']:+.3f}")
    print(s)
print("baselines:", {n: r['baseline'] for n, r in out.items()})
for n, r in out.items():
    c = r.get('vs_own_unsuppressed')
    if c:
        print(f"{n} vs own unsuppressed: dFlood pooled {c['pooled_diff']:+.4f} {c['pooled_diff_ci95']}, macro {c['macro_diff']:+.4f}, "
              f"dWater {c['water_pooled_diff']:+.4f} {c['water_pooled_diff_ci95']}, R {c['reliability_R']}, worst {c['worst_event_change']:+.4f}")
