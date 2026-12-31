"""Independent recheck: every number printed in natfig_c2 is recomputed here
from the source tables, with no value taken from the figure script."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, json
from scipy import stats
S=_R+'/pcmrf_stat/'; RHO=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x); se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO))
    return x.mean(), 2*stats.t.sf(abs(x.mean()/se),n-1), int((x>0).sum()), n
def tost(x,marg=0.05):
    x=np.asarray(x,float); n=len(x); se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO)); m=x.mean()
    return max(stats.t.sf((m+marg)/se,n-1), stats.t.cdf((m-marg)/se,n-1))
def holm(ps):
    ps=np.asarray(ps,float); k=len(ps); o=np.argsort(ps); a=np.empty(k); r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a
PC=pd.read_csv(_R+'/final/pcmrf_v2_by_receptor.csv')
RT=pd.read_csv(S+'molor_retrain_by_receptor.csv'); L1=pd.read_csv(S+'x3_molor_subset.csv')
k=['label','seed','fold']
D=L1[k+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
  RT[k+['auroc_molor_rt','ap_molor_rt','auroc_null']],on=k,suffixes=('_L1','_L2')).merge(
  PC[k+['auroc_pcmrf']],on=k)
print("merged rows %d (expect 50)"%len(D))
print("null identical across the three arms: max diff %.2e"%np.abs(D.auroc_null_L1-D.auroc_null_L2).max())
print("\npanel a")
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]; nul=s.auroc_null_L1.values
    print("  %s  null AUROC %.4f"%(lab,nul.mean()))
    for nm,c in [('MolOR published','auroc_molor'),('MolOR refit','auroc_molor_rt'),('PCM-RF refit','auroc_pcmrf')]:
        d=s[c].values-nul; m,p,pos,n=nb(d)
        print("    %-16s mean %+.3f  P %s  TOST %.3f  %2d/%d"
              %(nm,m,('%.3f'%p if p>=0.001 else '<0.001'),tost(d),pos,n))
print("\npanel b  (published weights minus refit, MolOR)")
ps=[];rows=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_molor_rt'),('AP','ap_molor','ap_molor_rt')]:
        m,p,pos,n=nb(s[a].values-s[b].values); ps.append(p); rows.append((lab,met,m,pos,n))
for (lab,met,m,pos,n),q in zip(rows,holm(np.array(ps))):
    print("    %-9s %-5s mean %+.3f  Holm q %s  %2d/%d"%(lab,met,m,('%.3f'%q if q>=0.001 else '<0.001'),pos,n))
print("\npanel c")
ST=json.load(open(_R+'/final/strictness_v2.json')); STO=json.load(open(S+'strictness.json'))
for nm,key,src in [('pocket','pocket',ST),('residue table','sequence',ST),('sequence embedding','esm',STO),('compound block','descriptor',ST)]:
    e=src[key]; v=np.array(e['folds'])
    print("    %-20s %3d of %3d distinct | twin %.3f [%.3f,%.3f] n=%d"
          %(nm,e['distinct'],e['total'],v.mean(),v.min(),v.max(),len(v)))
