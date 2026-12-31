import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
# Runs deliberately under two scikit-learn versions (1.5.2 and 1.9.1) to measure their divergence; not pinned by design.
import numpy as np,sys,json,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
ri,ci=z['ridx'],z['cidx']; nR,nC=ri.max()+1,ci.max()+1; out={}
for lab in ['y_off','y_on']:
    y=z[lab].astype(float); au=[]
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,ri):
            gm=y[tr].mean()
            pr=np.bincount(ri[tr],weights=y[tr],minlength=nR); tr_r=np.bincount(ri[tr],minlength=nR)
            pc=np.bincount(ci[tr],weights=y[tr],minlength=nC); tc=np.bincount(ci[tr],minlength=nC)
            pir=np.where(tr_r>0,pr/np.maximum(tr_r,1),gm); pic=np.where(tc>0,pc/np.maximum(tc,1),gm)
            s=pir[ri[te]]*pic[ci[te]]
            au.append(float(roc_auc_score(y[te],s)) if np.ptp(s)>0 else 0.5)
    out[lab]=au
json.dump({'v':sklearn.__version__,'auroc':out},open(sys.argv[1],'w'))
