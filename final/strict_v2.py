"""Split strictness measured in the representation each model consumes.
Receptor axis under a receptor-grouped split; compound axis under a
compound-grouped split. No labels are used except to form the folds."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
rid,cid=z['rid'],z['cid']; ridx,cidx=z['ridx'],z['cidx']
POC=z['RFEAT'][:,z['poc27_sel']]           # pocket encoding, 65 columns
SEQ=z['RFEAT']                              # full residue table, 398 columns
CMP=z['CFEAT']                              # compound descriptors, 164 columns
def twin(group,key,y):
    r=[]
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,group):
            if y[te].sum()<1 or (y[te]==0).sum()<1: continue
            s=set(map(tuple,key[tr])); r.append(float(np.mean([tuple(k) in s for k in key[te]])))
    return r
out={}
for name,mat,idx,grp,axis in [
    ('pocket',POC,ridx,rid,'receptor'),
    ('sequence',SEQ,ridx,rid,'receptor'),
    ('descriptor',CMP,cidx,cid,'compound')]:
    e={}
    for lab in ['y_off','y_on']:
        e[lab]=twin(grp,mat[idx],z[lab])
    out[name]=dict(axis=axis,features=int(mat.shape[1]),
                   distinct=int(len(np.unique(mat,axis=0))),total=int(mat.shape[0]),
                   folds=e['y_off'], folds_on=e['y_on'])
    f=np.array(e['y_off'])
    print('%-11s %-9s %3d feat | %3d/%3d distinct | twin OFF %.4f [%.4f,%.4f]  ON %.4f'
          %(name,out[name]['axis'],out[name]['features'],out[name]['distinct'],out[name]['total'],
            f.mean(),f.min(),f.max(),np.mean(e['y_on'])))
json.dump(out,open(_R+'/final/strictness_v2.json','w'),indent=1)
print('saved strictness_v2.json')
