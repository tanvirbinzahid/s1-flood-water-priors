"""Isolated brightness matching, eval-only, on ks_moco_evprem_n212_s0..6 (reproduces flood_ks.py test-time pipeline)."""
import json, os, sys
import numpy as np, torch, segmentation_models_pytorch as smp
from scipy import stats
torch.set_num_threads(2)
C='cache_ks'; dev='cuda'
TRAIN=[130,470,555,118,174,324,421,554,427,518,502,498,497,496,492,147,267,273,275,417,567,1111011,1111004,1111009,1111010,1111006,1111005]
VAL=[514,559,279,520,437,1111003,1111008]
TEST=[321,561,445,562,411,1111002,277,1111007,205,1111013]
assert not set(TRAIN)&set(TEST) and not set(VAL)&set(TEST)
M=json.load(open(f'{C}/test_GRD/meta.json'));N=M['N'];S=M['samples']
X=np.memmap(f'{C}/test_GRD/X.f16',np.float16,'r',shape=(N,3,2,224,224))
Y=np.memmap(f'{C}/test_GRD/Y.i8',np.int8,'r',shape=(N,224,224))
ev=np.array([s['actid'] for s in S]); te=np.where(np.isin(ev,TEST))[0]
print('test chips',len(te),flush=True)
MEAN=torch.tensor([-12.59,-20.26],device=dev).view(1,2,1,1);STD=torch.tensor([5.26,5.91],device=dev).view(1,2,1,1)
sh=json.load(open(f'{C}/test_GRD/pre_shift_q75.json'))
# chips of test events: any from train/val events? (b) check
print('test-event chips total in cache',int(np.isin(ev,TEST).sum()),'; chips of those events in non-test lists',int(sum(((ev==e)&~np.isin(ev,TEST)).sum() for e in TEST)))
SH={}
SH['o']=np.array([sh[str(int(ev[k]))] for k in te],np.float32)
a=np.zeros((len(te),2),np.float32); a2=np.zeros((len(te),2),np.float32)
for i,k in enumerate(te):
    x=np.asarray(X[k],np.float32); E,P=x[0].reshape(2,-1),x[1].reshape(2,-1)
    a[i]=np.percentile(E,75,axis=1)-np.percentile(P,75,axis=1)
    v=(E>-29.99).all(0)&(P>-29.99).all(0)&np.isfinite(E).all(0)&np.isfinite(P).all(0)
    a2[i]=(np.percentile(E[:,v],75,axis=1)-np.percentile(P[:,v],75,axis=1)) if v.sum()>=100 else sh[str(int(ev[k]))]
SH['a']=a; SH['a2']=a2; SH['n']=np.zeros_like(a)
print('shift means o/a/a2',[SH[k].mean(0).round(2).tolist() for k in('o','a','a2')],flush=True)
def cnt(p,y):
    v=y>=0;o={}
    for nm,pp,tt in(('flood',p==2,y==2),('perm',p==1,y==1),('water',p>=1,y>=1),('nw',p==0,y==0)):
        q=pp&v;t=tt&v;o[nm]=np.array([(q&t).sum(),(q&~t).sum(),(~q&t).sum()],np.int64)
    return o
@torch.no_grad()
def run(model,vk):
    out={}; shv=SH[vk]
    for i in range(0,len(te),32):
        b=te[i:i+32]; x=torch.from_numpy(np.asarray(X[b],dtype=np.float32)).to(dev)
        s=torch.from_numpy(shv[i:i+32]).to(dev)[:,:,None,None]
        inp=torch.cat([(x[:,0]-MEAN)/STD,(x[:,1]+s-MEAN)/STD],1)
        with torch.autocast('cuda',dtype=torch.float16): lo=model(inp).float()
        p=lo.argmax(1).cpu().numpy(); y=np.asarray(Y[b]).copy(); y[y==3]=-1
        for j,k in enumerate(b):
            c=cnt(p[j],y[j]); e=out.setdefault(str(int(ev[k])),None)
            out[str(int(ev[k]))]=c if e is None else {m:e[m]+c[m] for m in c}
    return {e:{m:v[m].tolist() for m in v} for e,v in out.items()}
iou=lambda c:c[0]/max(sum(c),1)
try:
    R={}
    for s in range(7):
        m=smp.Unet('resnet50',encoder_weights=None,in_channels=4,classes=3)
        m.load_state_dict(torch.load(f'models_ks/ks_moco_evprem_n212_s{s}.pt',weights_only=True));m=m.to(dev).eval()
        st=json.load(open(f'results_ks_g8/ks_moco_evprem_n212_s{s}.json'))
        for vk in('o','a','a2','n'):
            R.setdefault(vk,{})[s]=run(m,vk)
            if vk=='o':
                f=iou(np.sum([R['o'][s][e]['flood'] for e in R['o'][s]],0)); print('seed',s,'recomputed',round(f,4),'stored',round(st['test']['flood'],4),flush=True)
                if s<2 and abs(f-st['test']['flood'])>=5e-5: print('REPRODUCTION FAILED');json.dump({'fail':True,'seed':s,'got':f,'stored':st['test']['flood']},open('results_jstars/iso_match_ks.json','w'));sys.exit(1)
                # also per-event compare
                d=max(abs(iou(R['o'][s][e]['flood'])-iou(st['per_event'][e]['base']['flood'])) for e in R['o'][s]);print(' max per-event IoU diff',d)
        del m;torch.cuda.empty_cache()
    json.dump({'variants':{'o':'original per-event q75','a':'per-chip q75 (all pixels, ks_preshift style)','a2':'per-chip q75 over pixels valid in both images (>-30 dB)','n':'no shift'},'counts':{k:{str(s):v for s,v in d.items()} for k,d in R.items()}},open('results_jstars/iso_match_ks.json','w'))
finally:
    open('logs_tgrs/iso_eval_done','w').close()
