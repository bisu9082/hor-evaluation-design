"""N7 oracle: the best score any function of the model input could assign.
Distinct input = (distinct pocket-encoding vector, distinct compound-descriptor
vector), which is what PCM-RF consumes. Uses labels, so it is an oracle and an
upper bound, not a model."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
from sklearn.metrics import roc_auc_score, average_precision_score
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
R=z['RFEAT'][:,z['poc27_sel']]; C=z['CFEAT']; ridx,cidx=z['ridx'],z['cidx']
_,ri=np.unique(R,axis=0,return_inverse=True); _,ci=np.unique(C,axis=0,return_inverse=True)
_,inp=np.unique(ri[ridx].astype(np.int64)*10**6+ci[cidx],return_inverse=True)
out={}
for lab in ['y_off','y_on']:
    y=z[lab].astype(float)
    pos=np.bincount(inp,weights=y,minlength=inp.max()+1)
    tot=np.bincount(inp,minlength=inp.max()+1)
    o=(pos/np.maximum(tot,1))[inp]
    au,ap=[],[]
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(
                np.zeros((len(y),1)),y,ridx):
            if y[te].sum()<1 or (y[te]==0).sum()<1: continue
            au.append(roc_auc_score(y[te],o[te])); ap.append(average_precision_score(y[te],o[te]))
    share=float(np.mean([(pos[i]>0) and (tot[i]-pos[i]>0) for i in inp[y==1]]))
    out[lab]=dict(auroc=float(np.mean(au)),auroc_sd=float(np.std(au,ddof=1)),
                  ap=float(np.mean(ap)),positives_sharing_with_negative=share,
                  distinct_inputs=int(inp.max()+1))
    print('%s AUROC %.4f +- %.4f | AP %.4f | positives sharing an input with a negative %.1f%% | distinct inputs %d'
          %(lab,out[lab]['auroc'],out[lab]['auroc_sd'],out[lab]['ap'],100*share,out[lab]['distinct_inputs']))
json.dump(out,open(_R+'/audit/oracle_n7.json','w'),indent=1)
