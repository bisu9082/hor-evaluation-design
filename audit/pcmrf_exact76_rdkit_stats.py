"""The combination the paper does not report: the open descriptor block with the alignment correction.

The open RDKit compound block of Supplementary Note 3 and the alignment correction of
Supplementary Note 2 were also run together. Nothing in the manuscript cites the result, and the
file this writes is kept so that the set of refits that were run is visible rather than hidden.

The comparator is the open-descriptor arm, not the main arm. What this combination adds to that
arm is the alignment correction alone, and the mtry grid of a 229-feature design is the grid that
arm used, so no other table can be merged against this one; merging the main arm fails the mtry
assertion below rather than producing a wrong number quietly.

Usage: pcmrf_exact76_rdkit_stats.py
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json
from scipy import stats
C=0.25; J=25
def nb(x):
    x=np.asarray(x,float); assert len(x)==J; se=x.std(ddof=1)*np.sqrt(1/J+C); h=stats.t.ppf(.975,J-1)*se
    return dict(d=x.mean(),lo=x.mean()-h,hi=x.mean()+h,P=2*stats.t.sf(abs(x.mean()/se),J-1),pos=int((x>0).sum()))
def holm(ps):
    ps=np.asarray(ps,float);k=len(ps);o=np.argsort(ps);q=np.empty(k);r=0.
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); q[ix]=min(1.,r)
    return q
def tost(x,m):
    x=np.asarray(x,float); se=x.std(ddof=1)*np.sqrt(1/J+C); return max(stats.t.sf((x.mean()+m)/se,J-1),stats.t.cdf((x.mean()-m)/se,J-1))
new=pd.read_csv(_R+'/audit/pcmrf_exact76_rdkit_by_receptor.csv'); old=pd.read_csv(_R+'/final/pcmrf_rdkit_by_receptor.csv')
assert len(new)==50 and not new.duplicated(['label','seed','fold']).any()
m=new.merge(old,on=['label','seed','fold'],suffixes=('','_main')); assert len(m)==50
assert np.abs(m.auroc_null-m.auroc_null_main).max()<1e-12 and (m.mtry==m.mtry_main).all() and (m.n==m.n_main).all()
out={}; fam=[]; keys=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=m[m.label==lab]
    for met,col in [('AUROC','d_auroc'),('AP','d_ap')]:
        r=nb(s[col]); r['main']=nb(s[col+'_main']); out[f'{lab}|{met}']=r; fam.append(r['P']); keys.append(f'{lab}|{met}')
    out[f'{lab}|tost']={str(k):float(tost(s.d_auroc,k)) for k in (0.01,0.02,0.05)}
    ch=s.auroc_pcmrf-s.auroc_pcmrf_main; out[f'{lab}|change']=dict(mean=float(ch.mean()),min=float(ch.min()),max=float(ch.max()),folds_up=int((ch>0).sum()),paired=nb(ch))
for k,q in zip(keys,holm(fam)): out[k]['q']=float(q)
json.dump(out,open(_R+'/audit/pcmrf_exact76_rdkit_stats.json','w'),indent=1,default=float)
for k in keys:
    r=out[k]; print('%-16s corrected %+.4f [%+.3f,%+.3f] P=%.3f q=%.3f %2d/25 | open block alone %+.4f P=%.3f'%(k,r['d'],r['lo'],r['hi'],r['P'],r['q'],r['pos'],r['main']['d'],r['main']['P']))
for lab in ['ec50_OFF','ec50_ON']:
    print(lab,'TOST',out[lab+'|tost'],'| AUROC change vs the open block alone: mean %+.4f range [%+.4f,%+.4f], up in %d/25, paired P=%.3f'%(out[lab+'|change']['mean'],out[lab+'|change']['min'],out[lab+'|change']['max'],out[lab+'|change']['folds_up'],out[lab+'|change']['paired']['P']))
