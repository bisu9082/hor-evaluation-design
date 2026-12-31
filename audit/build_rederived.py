"""Grantham features from the anchored re-derivation. Receptors whose own sequence embeds
their row exactly keep the row (known answer)."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,re
TM=[f"{a:.2f}" for a in np.arange(132,166)/100]+[f"{a:.2f}" for a in np.arange(239,268)/100]+[f"{a:.2f}" for a in np.arange(325,356)/100]+[f"{a:.2f}" for a in np.arange(440,462)/100]+[f"EClII{i}" for i in range(1,24)]+[f"{a:.2f}" for a in np.arange(537,566)/100]+[f"{a:.2f}" for a in np.arange(632,657)/100]+[f"{a:.2f}" for a in np.arange(735,756)/100]
G=json.load(open('/tmp/grantham.json')); J=json.load(open(_R+'/audit/rederive_anchored.json'))
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True); RC=[str(x) for x in z['RCOLS']]
rowof={int(a):int(b) for a,b in zip(z['rid'],z['ridx'])}; coh=sorted(rowof); p2c={p:i for i,p in enumerate(TM)}
ff=pd.read_csv(_R+'/audit/feature_fidelity.csv').set_index('id')
old=z['RFEAT'][[rowof[c] for c in coh]].astype(float); new=old.copy(); spec=[re.match(r'Res(.+?)(Comp|Polar|Vol)$',c).groups() for c in RC]
for k,c in enumerate(coh):
    if ff.deficit[c]==0: continue
    cols=J['cols'][str(c)]
    new[k]=[G[prop][cols[p2c[p]]] for p,prop in spec]
sel=z['poc27_sel']; ch398=~np.isclose(old,new).all(1); ch65=~np.isclose(old[:,sel],new[:,sel]).all(1)
mm=np.array([J['mismatch'][str(c)] for c in coh]); far=mm>10
print('receptors whose residue-table row changes: %d | whose pocket vector changes: %d | flagged (>10 mismatching columns): %d'%(ch398.sum(),ch65.sum(),far.sum()))
np.save(_R+'/audit/residue398_rebuilt.npy',new); np.save(_R+'/audit/pocket65_rebuilt.npy',new[:,sel]); np.save(_R+'/audit/rederived_flagged.npy',far)
json.dump(dict(changed_residue=int(ch398.sum()),changed_pocket=int(ch65.sum()),flagged=int(far.sum()),G=J['G'],validation=J['validation']),open(_R+'/audit/build_rederived.json','w'))
