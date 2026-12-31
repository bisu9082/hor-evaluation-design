import numpy as np, pandas as pd
from scipy import stats
df=pd.read_csv('pcmrf_by_receptor.csv')
J=25; rho=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1.0/n+rho/(1-rho))
    t=x.mean()/se
    return x.mean(), x.std(ddof=1), t, 2*stats.t.sf(abs(t),n-1), int((x>0).sum()), n

rows=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=df[df.label==lab]
    for met,col in [('AUROC','d_auroc'),('AP','d_ap')]:
        m,sd,t,p,pos,n=nb(s[col])
        rows.append(dict(label=lab,metric=met,mean=m,sd=sd,t=t,p=p,pos=pos,n=n,
                         pcmrf=s['auroc_pcmrf'].mean() if met=='AUROC' else s['ap_pcmrf'].mean(),
                         null=s['auroc_null'].mean() if met=='AUROC' else s['ap_null'].mean()))
R=pd.DataFrame(rows)
# Holm over the 4 tests
o=np.argsort(R['p'].values); k=len(R); adj=np.empty(k)
run=0.0
for i,ix in enumerate(o):
    v=(k-i)*R['p'].values[ix]; run=max(run,v); adj[ix]=min(1.0,run)
R['q_holm']=adj
pd.set_option('display.width',200)
print(R[['label','metric','pcmrf','null','mean','sd','pos','n','t','p','q_holm']].to_string(index=False,float_format=lambda v:f'{v:.4f}'))
print()
# 95% CI on the NB-corrected scale
for _,r in R.iterrows():
    s=df[df.label==r.label]; x=s['d_auroc' if r.metric=='AUROC' else 'd_ap'].values
    n=len(x); se=x.std(ddof=1)*np.sqrt(1.0/n+rho/(1-rho)); h=stats.t.ppf(0.975,n-1)*se
    print(f'{r.label:9s} d{r.metric:5s}  {x.mean():+.4f}  NB-95%CI [{x.mean()-h:+.4f}, {x.mean()+h:+.4f}]')
print()
# equivalence check: is |d| bounded below a 0.02 AUROC margin?
for lab in ['ec50_OFF','ec50_ON']:
    x=df[df.label==lab]['d_auroc'].values; n=len(x)
    se=x.std(ddof=1)*np.sqrt(1.0/n+rho/(1-rho))
    for M in (0.02,0.05):
        t1=(x.mean()+M)/se; t2=(M-x.mean())/se
        p=max(stats.t.sf(t1,n-1),stats.t.sf(t2,n-1))
        print(f'TOST {lab} dAUROC margin +-{M}: p={p:.4f}  {"equivalent" if p<0.05 else "not shown"}')
