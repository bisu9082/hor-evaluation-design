"""Audit of the fold-dependent descriptive quantities in the claims document. Every value is
computed here from the bundle on the pinned folds; nothing is read from a figure data file.
(Inferential numbers are audited by audit22.py against stats_v22.json.)"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,re,sys,json,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
txt=open(sys.argv[1],encoding='utf-8').read()
for _ in range(3): txt=re.sub(r'\\cl\{((?:[^{}]|\{[^{}]*\})*)\}',r'\1',txt)
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
rid,cid,ridx,cidx=z['rid'],z['cid'],z['ridx'],z['cidx']; Y={'ec50_OFF':z['y_off'].astype(int),'ec50_ON':z['y_on'].astype(int)}
res=[]
TOK={m.group(0).replace(',','') for m in re.finditer(r'[-+]?\d[\d,]*(?:\.\d+)?',re.sub(r'-{2,}',' ',txt))}
def chk(tag,val,fmt='%.3f'):
    s=fmt%val; res.append((tag,s,s.replace(',','') in TOK))
def ids(M,idx):                      # integer id of each pair's entity vector
    _,inv=np.unique(np.round(M.astype(float),6),axis=0,return_inverse=True); return inv[idx]
REP=[('pocket',z['RFEAT'][:,z['poc27_sel']],ridx,rid),('residue table',z['RFEAT'],ridx,rid),('compound descriptors',z['CFEAT'],cidx,cid)]
for name,M,idx,grp in REP:
    v=ids(M,idx); coh=np.unique(idx); _,cnt=np.unique(np.round(M[coh].astype(float),6),axis=0,return_counts=True)
    chk(name+' distinct',len(cnt),'%d'); chk(name+' shared',cnt[cnt>1].sum(),'%d')
    for lab,y in Y.items():
        tw=[]
        for seed in [42,0,1,7,2025]:
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,grp):
                tw.append(np.isin(v[te],v[tr]).mean())
        tw=np.array(tw); chk('%s twin %s'%(name,lab),tw.mean()); chk('%s twin min %s'%(name,lab),tw.min()); chk('%s twin max %s'%(name,lab),tw.max())
ref=pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv').set_index(['label','seed','fold'])
for lab,y in Y.items():
    rs=[];cs=[];nul=[];dB=[];dev=0; LOW=min(globals().get('LOW',1.0),1.0)
    for seed in [42,0,1,7,2025]:
        for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,rid)):
            rs.append(np.isin(rid[te],rid[tr]).mean()); cs.append(np.isin(cid[te],cid[tr]).mean())
            g=y[tr].mean(); pc=pd.Series(y[tr]).groupby(cid[tr]).mean(); s=pd.Series(cid[te]).map(pc).fillna(g).values
            a=roc_auc_score(y[te],s); nul.append(a); dev=max(dev,abs(a-ref.loc[(lab,seed,f),'auroc_null']))
            kr=pd.Series(y[tr]).groupby(rid[tr]).sum(); kc=pd.Series(y[tr]).groupby(cid[tr]).sum()
            dB.append(roc_auc_score(y[te],pd.Series(rid[te]).map(kr).fillna(kr.mean()).values*pd.Series(cid[te]).map(kc).fillna(kc.mean()).values))
    LOW=min(LOW,min(cs)); chk('receptor seen '+lab,np.mean(rs),'%.4f'); chk('compound seen '+lab,np.mean(cs),'%.4f'); chk('null AUROC '+lab,np.mean(nul)); chk('degree null '+lab,np.mean(dB))
    assert dev<1e-12,('compound-rate null differs from the stored rate-form null',lab,dev)
chk('compound seen lowest fold',LOW,'%.4f')
O=json.load(open(_R+'/audit/oracle_n7.json'))
for k,l in [('y_off','OFF'),('y_on','ON')]: chk('oracle AP '+l+' (oracle_n7.py, pinned)',O[k]['ap'],'%.4f'); chk('oracle AUROC sd '+l,O[k]['auroc_sd'],'%.4f')
bad=[r for r in res if not r[2]]
for t,s,ok in res: print('%-44s %-8s %s'%(t,s,'FOUND' if ok else 'ABSENT'))
print('checked %d | found %d | absent %d'%(len(res),len(res)-len(bad),len(bad)))
