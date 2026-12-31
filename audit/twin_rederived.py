"""Exact-match twin rate, shared-vector groups and nearest-neighbour distance for the receptor
representations, as matched by name (main analysis) and as re-derived from each sequence."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,json,sklearn
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedGroupKFold
assert sklearn.__version__=="1.5.2"
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
rid,ridx=z['rid'],z['ridx']; rowof={int(r):int(i) for r,i in zip(rid,ridx)}; coh=sorted(rowof)
pos={c:k for k,c in enumerate(coh)}; e=np.array([pos[int(r)] for r in rid])      # pair -> cohort entity
sel=z['poc27_sel']; rows=[rowof[c] for c in coh]
REP={'pocket|name-matched':z['RFEAT'][rows][:,sel].astype(float),'pocket|re-derived':np.load(_R+'/audit/pocket65_rebuilt.npy'),
     'residue table|name-matched':z['RFEAT'][rows].astype(float),'residue table|re-derived':np.load(_R+'/audit/residue398_rebuilt.npy')}
out={}
for name,M in REP.items():
    gap=np.isnan(M).any(1); Mk=np.round(np.nan_to_num(M,nan=-99.0),4)
    _,inv,cnt=np.unique(Mk,axis=0,return_inverse=True,return_counts=True)
    s=Mk.std(0); s[s==0]=1; Z=(Mk-Mk.mean(0))/s
    res=dict(distinct=int(len(cnt)),shared=int(cnt[cnt>1].sum()),largest=int(cnt.max()),gap_receptors=int(gap.sum()),group_sizes=cnt.tolist())
    for lab in ['y_off','y_on']:
        y=z[lab]; tw=[]; nn=[]
        for seed in [42,0,1,7,2025]:
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,rid):
                trk=set(inv[np.unique(e[tr])].tolist()); tw.append(float(np.mean([inv[i] in trk for i in e[te]])))
                tre=np.unique(e[tr]); tee=np.unique(e[te]); d=cdist(Z[tee],Z[tre]).min(1)/np.sqrt(Z.shape[1])
                look=np.full(len(coh),np.nan); look[tee]=d; nn.append(look[e[te]])
        res['twin_'+lab]=tw
        if lab=='y_off': res['nn_y_off']=np.round(np.concatenate(nn),5).tolist()
    out[name]=res
    print('%-28s distinct %3d | shared %3d | largest %d | gaps %d | twin OFF %.4f [%.3f,%.3f]  ON %.4f [%.3f,%.3f]'%(name,res['distinct'],res['shared'],res['largest'],res['gap_receptors'],
          np.mean(res['twin_y_off']),min(res['twin_y_off']),max(res['twin_y_off']),np.mean(res['twin_y_on']),min(res['twin_y_on']),max(res['twin_y_on'])))
json.dump(out,open(_R+'/audit/twin_rederived.json','w'))
