"""Fold-dependent quantities of C2 recomputed on the pinned folds: seen fractions, the
rate-form null, and the degree-form null under both fallback conventions."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
assert sklearn.__version__=="1.5.2",sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True); rid,cid=z['rid'],z['cid']
ref=pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv').set_index(['label','seed','fold'])
out={}
for lab,key in [('ec50_OFF','y_off'),('ec50_ON','y_on')]:
    y=z[key].astype(int); rs=[];cs=[];nul=[];dA=[];dB=[];dev=[]
    for seed in [42,0,1,7,2025]:
        for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,rid)):
            rs.append(np.isin(rid[te],rid[tr]).mean()); cs.append(np.isin(cid[te],cid[tr]).mean())
            g=y[tr].mean(); pr=pd.Series(y[tr]).groupby(rid[tr]).mean(); pc=pd.Series(y[tr]).groupby(cid[tr]).mean()
            s=pd.Series(rid[te]).map(pr).fillna(g).values*pd.Series(cid[te]).map(pc).fillna(g).values
            a=roc_auc_score(y[te],s); nul.append(a); dev.append(abs(a-ref.loc[(lab,seed,f),'auroc_null']))
            kr=pd.Series(y[tr]).groupby(rid[tr]).sum(); kc=pd.Series(y[tr]).groupby(cid[tr]).sum()
            sA=pd.Series(rid[te]).map(kr).fillna(0).values*pd.Series(cid[te]).map(kc).fillna(0).values
            sB=pd.Series(rid[te]).map(kr).fillna(kr.mean()).values*pd.Series(cid[te]).map(kc).fillna(kc.mean()).values
            dA.append(0.5 if np.ptp(sA)==0 else roc_auc_score(y[te],sA)); dB.append(roc_auc_score(y[te],sB))
    out[lab]=dict(receptor_seen=float(np.mean(rs)),receptor_seen_max=float(np.max(rs)),compound_seen=float(np.mean(cs)),compound_seen_min=float(np.min(cs)),
                  null=float(np.mean(nul)),max_dev_from_stored=float(np.max(dev)),degree_zero=float(np.mean(dA)),degree_mean=float(np.mean(dB)))
    print(lab,json.dumps(out[lab]))
json.dump(out,open(_R+'/audit/fold_dependent_152.json','w'),indent=1)
