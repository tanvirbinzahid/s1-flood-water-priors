"""Summary of the TGRS-review round (PROGRESS.md 2026-11-22 19:30): CPU only, skips missing inputs.
(1) results_ks/maperr.json map-error sensitivity; (2) three new input arms; (3) fixed-step label budget.
Writes results_ks/summ_tgrs.json."""
import glob
import json
import os

import numpy as np
from scipy import stats

R = os.path.dirname(os.path.abspath(__file__))
OUT = f'{R}/results_ks/summ_tgrs.json'
EV = ['205', '277', '321', '411', '445', '561', '562', '1111002', '1111007', '1111013']
OUTD, MISSING = {}, []


def miss(m):
    MISSING.append(m); print('MISSING:', m)


def iou(c):
    c = np.asarray(c, float); return c[..., 0] / np.maximum(c.sum(-1), 1)


def ttest(d):
    d = np.asarray(d, float)
    if len(d) < 2 or d.std(ddof=1) == 0:
        return None
    return float(stats.ttest_1samp(d, 0).pvalue)


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def f(x, w=7, p=4, sign=False):
    return f"{'--':>{w}}" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:{'+' if sign else ''}{w}.{p}f}"


# ---------------------------------------------------------------- (1) map error
def part1():
    p = f'{R}/results_ks/maperr.json'
    if not os.path.exists(p):
        return miss('results_ks/maperr.json')
    res = json.load(open(p)); seeds = sorted(res, key=int)
    print(f'\n=== (1) map-error sensitivity, seeds {seeds} ===')
    if len(seeds) < 7:
        miss(f'maperr seeds {[s for s in map(str, range(7)) if s not in res]}')
    evs = sorted({e for s in seeds for e in res[s]})
    variants = list(res[seeds[0]][evs[0]].keys())

    def cnt(s, e, v, k):
        return np.array(res[s][e][v][k], float)

    def pooled(v, k='flood'):
        return np.array([iou(sum(cnt(s, e, v, k) for e in res[s])) for s in seeds])

    def evt(v, k='flood'):  # [seed, event] iou
        return np.array([[iou(cnt(s, e, v, k)) for e in evs] for s in seeds])

    bp, be, bw = pooled('base'), evt('base'), pooled('base', 'water')
    out = {}
    print(f"{'variant':9s} {'IoU':>7s} {'sd':>6s} {'dIoU':>8s} {'p':>7s} {'pos':>5s} {'evMacroD':>9s} {'imp/10':>6s} {'worstEv':>8s} "
          f"{'dWater':>8s} {'%tfVeto':>8s} {'%predVeto':>9s}")
    print(f"{'base':9s} {bp.mean():7.4f} {sd(bp):6.4f}")
    out['base'] = dict(iou_mean=float(bp.mean()), iou_sd=sd(bp))
    for v in variants:
        if v == 'base':
            continue
        pv = pooled(v); d = pv - bp; ed = (evt(v) - be).mean(0)  # event delta, seed-mean
        em = float(ed.mean()); wd = float((pooled(v, 'water') - bw).mean())
        dg = np.array([[np.array(res[s][e][v]['diag'], float) for e in evs] for s in seeds])  # [S,E,5]
        tf, tfp, tfv = dg[..., 0], dg[..., 1], dg[..., 2]
        pct_tf = float(100 * tfv.sum(1).__truediv__(np.maximum(tf.sum(1), 1)).mean())
        pct_pred = float(100 * tfv.sum(1).__truediv__(np.maximum(tfp.sum(1), 1)).mean())
        out[v] = dict(iou_mean=float(pv.mean()), iou_sd=sd(pv), delta=float(d.mean()), delta_sd=sd(d), p=ttest(d), n_pos=int((d > 0).sum()),
                      n_seeds=len(d), event_macro_delta=em, events_improved=int((ed > 0).sum()), n_events=len(evs), worst_event_delta=float(ed.min()),
                      water_iou_delta=wd, pct_true_flood_vetoed=pct_tf, pct_correct_pred_flood_vetoed=pct_pred)
        o = out[v]
        print(f"{v:9s} {o['iou_mean']:7.4f} {o['iou_sd']:6.4f} {o['delta']:+8.4f} {f(o['p'], 7, 4)} {o['n_pos']:>2d}/{len(d):<2d} {em:+9.4f} "
              f"{o['events_improved']:>6d} {o['worst_event_delta']:+8.4f} {wd:+8.4f} {pct_tf:8.2f} {pct_pred:9.2f}")
    # per-event veto% vs wc gain
    if 'wc' in variants:
        gain = (evt('wc') - be).mean(0)
        dg = np.array([[np.array(res[s][e]['wc']['diag'], float) for e in evs] for s in seeds])
        pv_ev = 100 * dg[..., 2].sum(0) / np.maximum(dg[..., 0].sum(0), 1)
        pv_pr = 100 * dg[..., 2].sum(0) / np.maximum(dg[..., 1].sum(0), 1)
        rho, pr = stats.spearmanr(pv_ev, gain); rho2, pr2 = stats.spearmanr(pv_pr, gain)
        print('\nper-event wc: event  %true-flood-vetoed  %pred-correct-vetoed  gain')
        for i, e in enumerate(evs):
            print(f'  {e:>8s} {pv_ev[i]:8.2f} {pv_pr[i]:8.2f} {gain[i]:+8.4f}')
        print(f'Spearman(%tf vetoed, wc gain) rho={rho:+.3f} p={pr:.3f} n={len(evs)};  (%pred vetoed) rho={rho2:+.3f} p={pr2:.3f}')
        out['per_event_wc'] = dict(events=evs, pct_tf_vetoed=pv_ev.tolist(), pct_pred_vetoed=pv_pr.tolist(), wc_gain=gain.tolist(),
                                   spearman_tf=[float(rho), float(pr)], spearman_pred=[float(rho2), float(pr2)], n=len(evs))
    OUTD['maperr'] = dict(seeds=seeds, variants=out)


# ---------------------------------------------------------------- loading helpers
def load(d, arm, n, seed_range=range(10)):
    r = {}
    for s in seed_range:
        p = f'{R}/{d}/ks_moco_{arm}_n{n}_s{s}.json'
        if os.path.exists(p):
            r[s] = json.load(open(p))
    return r


def ev_iou(j):  # per-event flood iou list in EV order
    return np.array([iou(j['per_event'][e]['base']['flood']) for e in EV])


def boot_ci(d, B=10000):
    rng = np.random.default_rng(0); d = np.asarray(d); n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def compare(A, Bd, label):
    seeds = sorted(set(A) & set(Bd))
    if not seeds:
        return None
    a = np.array([A[s]['test']['flood'] for s in seeds]); b = np.array([Bd[s]['test']['flood'] for s in seeds]); d = a - b
    ed = np.mean([ev_iou(A[s]) - ev_iou(Bd[s]) for s in seeds], 0)
    try:
        w = float(stats.wilcoxon(ed).pvalue)
    except ValueError:
        w = None
    o = dict(seeds=seeds, a_mean=float(a.mean()), a_sd=sd(a), b_mean=float(b.mean()), b_sd=sd(b), delta=float(d.mean()), delta_sd=sd(d), p=ttest(d),
             n_pos=int((d > 0).sum()), n_seeds=len(seeds), event_delta=float(ed.mean()), event_ci95=boot_ci(ed), events_improved=int((ed > 0).sum()),
             event_wilcoxon_p=w)
    print(f"  {label:22s} n={len(seeds)} A={o['a_mean']:.4f}±{o['a_sd']:.4f} B={o['b_mean']:.4f}±{o['b_sd']:.4f} d={o['delta']:+.4f} p={f(o['p'], 5, 3)} "
          f"pos={o['n_pos']}/{len(seeds)} | ev d={o['event_delta']:+.4f} CI[{o['event_ci95'][0]:+.4f},{o['event_ci95'][1]:+.4f}] "
          f"imp={o['events_improved']}/10 wilcoxon p={f(w, 5, 3)}")
    return o


# ---------------------------------------------------------------- (2) new arms
def part2():
    print('\n=== (2) new input arms (n212) ===')
    refs = {'ev': ('results_ks', 'ev'), 'evwc': ('results_ks', 'evwc'), 'evrand': ('results_ks', 'evrand'), 'evprem': ('results_ks_g8', 'evprem')}
    RL = {k: load(d, a, 212) for k, (d, a) in refs.items()}
    out = {}
    for arm in ('evwcshift', 'evrandm', 'evpm'):
        A = load('results_ks_tgrs', arm, 212)
        if not A:
            miss(f'results_ks_tgrs/ks_moco_{arm}_n212_s*.json'); continue
        if len(A) < 5:
            miss(f'{arm} seeds {[s for s in range(5) if s not in A]}')
        print(f' {arm} (seeds {sorted(A)})')
        out[arm] = {}
        for rn in ('ev', 'evwc', 'evrand') + (('evprem',) if arm == 'evpm' else ()):
            o = compare(A, {s: v for s, v in RL[rn].items() if s < 5}, f'{arm} - {rn}')
            if o:
                out[arm][rn] = o
    OUTD['new_arms'] = out


# ---------------------------------------------------------------- (3) budget
def budget_table(name, spec):
    """spec: list of (label, dir_ev_wc, n, seed_range)."""
    rows = {}
    print(f'\n {name}')
    print(f"  {'budget':8s} {'n':>2s} {'ev':>14s} {'ev+sup':>14s} {'evwc':>14s} {'supGain':>14s} {'chanGain':>14s} {'share(sup/chan)':>18s} {'share_of_means':>14s}")
    for lab, d, n, sr in spec:
        E, W = load(d, 'ev', n, sr), load(d, 'evwc', n, sr)
        seeds = sorted(s for s in set(E) & set(W) if E[s].get('test_sup'))
        if not seeds:
            miss(f'{name}: {lab} ({d} ev/evwc n{n})'); continue
        ev = np.array([E[s]['test']['flood'] for s in seeds])
        sp = np.array([E[s]['test_sup']['flood'] for s in seeds]); wc = np.array([W[s]['test']['flood'] for s in seeds])
        sg, cg = sp - ev, wc - ev; sh = sg / cg
        som = sg.mean() / cg.mean() if cg.mean() else None
        rows[lab] = dict(seeds=seeds, ev=[ev.mean(), sd(ev)], ev_sup=[sp.mean(), sd(sp)], evwc=[wc.mean(), sd(wc)], sup_gain=[sg.mean(), sd(sg)],
                         channel_gain=[cg.mean(), sd(cg)], share_mean=float(sh.mean()), share_sd=sd(sh), share_of_means=float(som) if som is not None else None,
                         steps=E[seeds[0]].get('steps'), batch=E[seeds[0]].get('batch'), n_train=E[seeds[0]].get('n_train'))
        rows[lab] = {k: ([float(x) for x in v] if isinstance(v, list) and k not in ('seeds',) else v) for k, v in rows[lab].items()}
        c = lambda t: f'{t[0]:.4f}±{t[1]:.4f}'
        r = rows[lab]
        print(f"  {lab:8s} {len(seeds):>2d} {c(r['ev']):>14s} {c(r['ev_sup']):>14s} {c(r['evwc']):>14s} {c(r['sup_gain']):>14s} {c(r['channel_gain']):>14s} "
              f"{r['share_mean']:8.3f}±{r['share_sd']:.3f} {r['share_of_means']:14.3f}")
    return rows


def trend(rows, order):
    sh = [(l, rows[l]['share_of_means']) for l in order if l in rows]
    if len(sh) < 2:
        return None
    v = [x for _, x in sh]
    falls = all(b < a for a, b in zip(v, v[1:]))
    return dict(order=[l for l, _ in sh], shares=v, monotone_falling=bool(falls), first_to_last=float(v[-1] - v[0]))


def part3():
    print('\n=== (3) label budget ===')
    fixed = budget_table('FIXED 4000 steps x batch 16 (results_ks_budget + results_ks_full)',
                         [('212', 'results_ks_budget', 212, range(5)), ('1000', 'results_ks_budget', 1000, range(5)), ('all', 'results_ks_full', 'all', range(5))])
    orig = budget_table('ORIGINAL variable-step runs (results_ks n212 s0-6, results_ks_n1000 s0-2, full s0-2)',
                        [('212', 'results_ks', 212, range(7)), ('1000', 'results_ks_n1000', 1000, range(3)), ('all', 'results_ks_full', 'all', range(3))])
    order = ['212', '1000', 'all']
    tf, to = trend(fixed, order), trend(orig, order)
    for nm, t in (('fixed-step', tf), ('original', to)):
        if t is None:
            print(f' {nm}: not enough budgets for a trend yet')
        else:
            print(f" {nm}: share(of means) over {t['order']} = {[round(x, 3) for x in t['shares']]} -> "
                  f"{'still falls monotonically with labels' if t['monotone_falling'] else 'does NOT fall monotonically (flattens/reverses)'}")
    if tf and len(tf['order']) < 3:
        print('  (fixed-step trend covers only budgets available so far)')
    OUTD['budget'] = dict(fixed=fixed, original=orig, trend_fixed=tf, trend_original=to)


for fn in (part1, part2, part3):
    try:
        fn()
    except Exception as e:  # keep going on partial / odd data
        import traceback; traceback.print_exc(); miss(f'{fn.__name__} failed: {e!r}')
OUTD['missing'] = MISSING
json.dump(OUTD, open(OUT, 'w'), indent=1, default=float)
print(f'\nwrote {OUT}; missing items: {len(MISSING)}')
