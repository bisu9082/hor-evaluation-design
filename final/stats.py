import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd
from scipy import stats
S=_R+'/pcmrf_stat/'
def nb(d,J=25,rho=0.25):
    m=np.mean(d); se=np.sqrt(np.var(d,ddof=1)*(1/J+rho/(1-rho)))
    t=stats.t.ppf(0.975,J-1)
    return m, 2*stats.t.sf(abs(m/se),J-1), m-t*se, m+t*se, se
def holm(ps):
    ps=np.asarray(ps,float); o=np.argsort(ps); n=len(ps); q=np.empty(n); run=0
    for i,ix in enumerate(o): run=max(run,(n-i)*ps[ix]); q[ix]=min(run,1.0)
    return q
def tost(d,marg=0.05,J=25,rho=0.25):
    se=np.sqrt(np.var(d,ddof=1)*(1/J+rho/(1-rho))); m=d.mean()
    return max(stats.t.sf((m+marg)/se,J-1), stats.t.cdf((m-marg)/se,J-1))

pr=pd.read_csv('pcmrf_v2_by_receptor.csv')          # PCM-RF layer two, REBUILT
mo=pd.read_csv(S+'molor_retrain_by_receptor.csv')   # MolOR layer two
x3=pd.read_csv(S+'x3_molor_subset.csv')             # MolOR layer one

print("="*74)
print("A. PCM-RF layer two, rebuilt feature block (Holm family = 4 cells)")
ps=[];rows=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=pr[pr.label==lab]
    for met,c in [('AUROC','d_auroc'),('AP','d_ap')]:
        m,p,lo,hi,_=nb(s[c].values); ps.append(p)
        rows.append((lab,met,m,lo,hi,p,int((s[c]>0).sum())))
q=holm(ps)
for (lab,met,m,lo,hi,p,k),qq in zip(rows,q):
    print("  %-9s d%-5s %+.4f [%+.4f,%+.4f]  P=%.3f  q=%.3f  %2d/25"%(lab,met,m,lo,hi,p,qq,k))
for lab in ['ec50_OFF','ec50_ON']:
    d=pr[pr.label==lab].d_auroc.values
    sm=pr[pr.label==lab].groupby('seed').d_auroc.mean()
    print("  %-9s TOST +-0.05 P=%.3f | seed means %s (%d/5 positive)"
          %(lab,tost(d),[f"{v:+.3f}" for v in sm.values],int((sm>0).sum())))

print("\n"+"="*74)
print("B. MolOR layer two (Holm family = 4 cells)")
ps=[];rows=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=mo[mo.label==lab]
    for met,c in [('AUROC','d_auroc'),('AP','d_ap')]:
        m,p,lo,hi,_=nb(s[c].values); ps.append(p); rows.append((lab,met,m,lo,hi,p,int((s[c]>0).sum())))
q=holm(ps)
for (lab,met,m,lo,hi,p,k),qq in zip(rows,q):
    print("  %-9s d%-5s %+.4f [%+.4f,%+.4f]  P=%.3f  q=%.3f  %2d/25"%(lab,met,m,lo,hi,p,qq,k))
print("  ec50_OFF  TOST +-0.05 P=%.3f"%tost(mo[mo.label=='ec50_OFF'].d_auroc.values))

print("\n"+"="*74)
print("C. MolOR layer one, published weights (same 27,231 pairs / same folds)")
for lab in ['ec50_OFF','ec50_ON']:
    s=x3[x3.label==lab]
    for met,c in [('AUROC','d_auroc'),('AP','d_ap')]:
        m,p,lo,hi,_=nb(s[c].values)
        print("  %-9s d%-5s %+.4f [%+.4f,%+.4f]  P=%.3g  %2d/25"%(lab,met,m,lo,hi,p,int((s[c]>0).sum())))

print("\n"+"="*74)
print("D. rho sensitivity, PCM-RF layer two")
for lab in ['ec50_OFF','ec50_ON']:
    d=pr[pr.label==lab].d_auroc.values; out=[]
    for r in [0.0,0.1,0.25,0.5]:
        se=np.sqrt(np.var(d,ddof=1)*(1/25+r/(1-r)))
        out.append("rho=%.2f P=%.3f"%(r,2*stats.t.sf(abs(d.mean()/se),24)))
    print("  %-9s %s"%(lab," | ".join(out)))

print("\n"+"="*74)
print("E. null AUROC (unchanged by the rebuild)")
for lab in ['ec50_OFF','ec50_ON']:
    print("  %-9s null %.4f | PCM-RF %.4f | MolOR L2 %.4f | MolOR L1 %.4f"
          %(lab,pr[pr.label==lab].auroc_null.mean(),pr[pr.label==lab].auroc_pcmrf.mean(),
            mo[mo.label==lab].auroc_molor.mean() if 'auroc_molor' in mo else float('nan'),
            x3[x3.label==lab].auroc_molor.mean() if 'auroc_molor' in x3 else float('nan')))
