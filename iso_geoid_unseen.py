import json, os
import numpy as np
from scipy import stats
R='results_geoid'; rng=np.random.default_rng(0)
tr={s['event_id'] for s in json.load(open('cache_geoid/train/meta.json'))['samples']}
te={s['event_id'] for s in json.load(open('cache_geoid/test/meta.json'))['samples']}
iou=lambda c:c[0]/max(sum(c),1)
runs={i:[json.load(open(f'{R}/geoid_moco_{i}_n212_s{s}.json')) for s in range(3)] for i in ('ev','evwc','evpre','evprem','evrand')}
pe0=set(runs['ev'][0]['per_event'])
print('test events in meta',len(te),'per_event',len(pe0),'train',len(tr), 'perevent==te',pe0==te)
unseen=sorted(pe0-tr); shared=sorted(pe0&tr)
ARMS={'ev':('ev',''),'ev+sup':('ev','sup'),'evwc':('evwc','base'),'evrand':('evrand','base'),'evpre':('evpre','base'),'evpre+sup':('evpre','sup'),'evprem':('evprem','base'),'evprem+sup':('evprem','sup')}
ARMS['ev']=('ev','base'); BASE={'ev+sup':'ev','evpre+sup':'evpre','evprem+sup':'evprem'}
def score(evs):
    out={}
    tf={e:runs['ev'][0]['per_event'][e]['base']['flood'][0]+runs['ev'][0]['per_event'][e]['base']['flood'][2] for e in evs}
    big=[e for e in evs if tf[e]>1000]
    out['n_events']=len(evs); out['n_big']=len(big); out['big']=big
    pooled={};M={}
    for a,(inp,k) in ARMS.items():
        pooled[a]=np.array([iou(np.sum([r['per_event'][e][k]['flood'] for e in evs],0)) for r in runs[inp]])
        M[a]=np.array([np.mean([iou(r['per_event'][e][k]['flood']) for r in runs[inp]]) for e in big])
    for a in ARMS:
        b=BASE.get(a,'ev'); d=pooled[a]-pooled[b]; row=dict(pooled=pooled[a].mean(),sd=pooled[a].std(ddof=1),per_seed=pooled[a].tolist(),d_pooled=d.mean(),n_pos=int((d>0).sum()),p=float(stats.ttest_1samp(d,0).pvalue) if a!='ev' and np.any(d) else None,
            macro=M[a].mean())
        de=M[a]-M[b]; bs=[de[rng.integers(0,len(de),len(de))].mean() for _ in range(10000)]
        i=int(de.argmin())
        row.update(d_macro=de.mean(),ci=np.percentile(bs,[2.5,97.5]).tolist(),improved=int((de>=0).sum()),worst=float(de.min()),worst_event=big[i])
        out[a]={k:(float(v) if isinstance(v,(np.floating,)) else v) for k,v in row.items()}
    return out
O={'unseen_events':unseen,'shared_events':shared,'n_test_events_meta':len(te),'unseen':score(unseen),'shared':score(shared)}
json.dump(O,open('results_jstars/geoid_unseen.json','w'),indent=1)
L=[f"Test events {len(pe0)}; unseen (not in train) {len(unseen)}; shared {len(shared)}","Unseen: "+', '.join(unseen),'']
for nm in('unseen','shared'):
    s=O[nm];L+= [f"### {nm}: {s['n_events']} events, {s['n_big']} with >1000 flood px",'','| arm | pooled IoU mean±SD | Δ vs base (seeds) | p | n+ | macro | Δ macro [95% CI] | improved | worst (event) |','|---|---|---|---|---|---|---|---|---|']
    for a in ARMS:
        r=s[a];p='' if r['p'] is None else f"{r['p']:.3f}"
        L.append(f"| {a} | {r['pooled']:.3f}±{r['sd']:.3f} | {r['d_pooled']:+.3f} | {p} | {r['n_pos']}/3 | {r['macro']:.3f} | {r['d_macro']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] | {r['improved']}/{s['n_big']} | {r['worst']:+.3f} ({r['worst_event']}) |")
    L.append('')
open('results_jstars/geoid_unseen.md','w').write('\n'.join(L));print('\n'.join(L))
