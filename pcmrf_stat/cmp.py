import numpy as np, pandas as pd
from scipy import stats
A=pd.read_csv('x3_molor_subset.csv')            # layer 1, same subset/folds
B=pd.read_csv('pcmrf_by_receptor.csv')          # layer 2
key=['label','seed','fold']
M=A[key+['auroc_molor','auroc_null','ap_molor','ap_null','d_auroc','d_ap']].merge(
  B[key+['auroc_pcmrf','auroc_null','ap_pcmrf','ap_null','d_auroc','d_ap']],on=key,suffixes=('_L1','_L2'))
print('matched folds', len(M))
print('null identical across the two runs:',
      np.allclose(M.auroc_null_L1,M.auroc_null_L2,atol=1e-9),
      '  max abs diff %.2e'%np.abs(M.auroc_null_L1-M.auroc_null_L2).max())
rho=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1.0/n+rho/(1-rho)); t=x.mean()/se
    h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),t,2*stats.t.sf(abs(t),n-1),x.mean()-h,x.mean()+h,int((x>0).sum())
print('\n=== layer 1 (MolOR, author weights) minus layer 2 (PCM-RF, retrained here) ===')
for lab in ['ec50_OFF','ec50_ON']:
    s=M[M.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_pcmrf'),('AP','ap_molor','ap_pcmrf')]:
        d=s[a].values-s[b].values
        mu,t,p,lo,hi,pos=nb(d)
        print(f'{lab:9s} {met:5s}  L1 {s[a].mean():.4f}  L2 {s[b].mean():.4f}  gap {mu:+.4f}  NB-95%CI [{lo:+.4f},{hi:+.4f}]  t {t:+.2f}  p {p:.2e}  pos {pos}/25')
print('\n=== the same MolOR scores, two label conventions (identical model, identical folds) ===')
for met,a,nl in [('AUROC','auroc_molor','auroc_null_L1'),('AP','ap_molor','ap_null_L1')]:
    off=M[M.label=='ec50_OFF']; on=M[M.label=='ec50_ON']
    print(f'MolOR {met:5s}  OFF {off[a].mean():.4f}  ON {on[a].mean():.4f}  drop {on[a].mean()-off[a].mean():+.4f}'
          f'   | null OFF {off[nl].mean():.4f} ON {on[nl].mean():.4f} rise {on[nl].mean()-off[nl].mean():+.4f}')
for met,a in [('AUROC','auroc_pcmrf'),('AP','ap_pcmrf')]:
    off=M[M.label=='ec50_OFF']; on=M[M.label=='ec50_ON']
    print(f'PCM-RF {met:5s} OFF {off[a].mean():.4f}  ON {on[a].mean():.4f}  drop {on[a].mean()-off[a].mean():+.4f}')
M.to_csv('layer_compare.csv',index=False)
