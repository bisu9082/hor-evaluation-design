"""Fig 4 data: exact-match twin rate (reproducing strict_v2), nearest-neighbour
distance to the training set in the same representation, and the size of the
duplicate groups each representation creates."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
rid,cid,ridx,cidx=z['rid'],z['cid'],z['ridx'],z['cidx']
_sel60=np.load(_R+'/poc60/poc60_sel.npy')
REPS=[('pocket',z['RFEAT'][:,z['poc27_sel']],ridx,rid,'receptor'),
      ('pocket 60',z['RFEAT'][:,_sel60],ridx,rid,'receptor'),
      ('residue table',z['RFEAT'],ridx,rid,'receptor'),
      ('compound descriptors',z['CFEAT'],cidx,cid,'compound')]
def zs(M):
    s=M.std(0); s[s==0]=1.0
    return (M-M.mean(0))/s
out={}
for name,M,idx,grp,axis in REPS:
    cohort=np.unique(idx)                   # entities that occur in the 27,231 pairs
    Mz=zs(M.astype(np.float64)); p=Mz.shape[1]
    ent=Mz                                  # one row per entity
    key=M[idx]                              # per pair, as strict_v2 does
    # duplicate-group sizes
    _,cnt=np.unique(M[cohort],axis=0,return_counts=True)
    res={'features':int(M.shape[1]),'distinct':int(len(cnt)),'total':int(len(cohort)),
         'table_rows':int(M.shape[0]),'shared':int(cnt[cnt>1].sum()),
         'axis':axis,'group_sizes':cnt.tolist()}
    for lab in ['y_off','y_on']:
        y=z[lab]; tw=[]; nn=[]
        for seed in [42,0,1,7,2025]:
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(
                    np.zeros((len(y),1)),y,grp):
                if y[te].sum()<1 or (y[te]==0).sum()<1: continue
                s=set(map(tuple,key[tr]))
                tw.append(float(np.mean([tuple(k) in s for k in key[te]])))
                tr_e=np.unique(idx[tr]); te_e=np.unique(idx[te])
                dmin=cdist(ent[te_e],ent[tr_e],'euclidean').min(1)/np.sqrt(p)
                look=np.full(ent.shape[0],np.nan); look[te_e]=dmin
                nn.append(look[idx[te]])                 # expand to test rows
        res['twin_'+lab]=tw
        if lab=='y_off': res['nn_y_off']=np.concatenate(nn).tolist()
    out[name]=res
    print('%-21s %3d feat | %3d/%3d distinct (table %d) | shared %3d | twin OFF %.4f ON %.4f | nn0 %.4f'%(
        name,res['features'],res['distinct'],res['total'],res['table_rows'],res['shared'],
        np.mean(res['twin_y_off']),np.mean(res['twin_y_on']),
        float(np.mean(np.array(res['nn_y_off'])==0))))
json.dump(out,open(_R+'/fig4/fig4_data.json','w'))
# guard against the recorded strictness file
old=json.load(open(_R+'/final/strictness_v2.json'))
for new_k,old_k in [('pocket','pocket'),('residue table','sequence'),('compound descriptors','descriptor')]:
    a=np.mean(out[new_k]['twin_y_off']); b=np.mean(old[old_k]['folds'])
    assert abs(a-b)<1e-12 and out[new_k]['distinct']==old[old_k]['distinct'], (new_k,a,b)
print('twin rates reproduce strictness_v2.json exactly')
