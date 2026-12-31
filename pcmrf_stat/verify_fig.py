"""Independent recheck of every number printed in the figure."""
import numpy as np, pandas as pd, json
from scipy import stats
RHO=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO)); h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),x.mean()-h,x.mean()+h,2*stats.t.sf(abs(x.mean()/se),n-1),int((x>0).sum()),n
def holm(ps):
    ps=np.asarray(ps,float);k=len(ps);o=np.argsort(ps);a=np.empty(k);r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a
RT=pd.read_csv('molor_retrain_by_receptor.csv'); PC=pd.read_csv('pcmrf_by_receptor.csv'); L1=pd.read_csv('x3_molor_subset.csv')
print('row counts: retrain %d, pcmrf %d, layer1 %d'%(len(RT),len(PC),len(L1)))
key=['label','seed','fold']
D=L1[key+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
   RT[key+['auroc_molor_rt','ap_molor_rt','auroc_null','ap_null']],on=key,suffixes=('_L1','_L2')).merge(
   PC[key+['auroc_pcmrf','ap_pcmrf']],on=key)
print('merged %d, unique (label,seed,fold) %d'%(len(D),D[key].drop_duplicates().shape[0]))
print('null AUROC identical across runs: max abs diff %.3e'%np.abs(D.auroc_null_L1-D.auroc_null_L2).max())
print('null AP identical: max abs diff %.3e'%np.abs(D.ap_null_L1-D.ap_null_L2).max())
print('folds per cell:', D.groupby('label').size().to_dict())
print()
print('PANEL a -- printed values')
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]
    print('  %s  null AUROC printed %.4f'%(lab,s.auroc_null_L1.mean()))
    for nm,c in [('MolOR, author weights','auroc_molor'),('MolOR, retrained here','auroc_molor_rt'),
                 ('PCM-RF, retrained here','auroc_pcmrf')]:
        d=s[c].values-s.auroc_null_L1.values; m,lo,hi,p,pos,n=nb(d)
        seeds=s.assign(d=d).groupby('seed').d.mean().values
        print('    %-24s mean %+.3f  P %s  folds %d/%d  CI [%+.4f,%+.4f]  seeds %s'
              %(nm,m,('%.3f'%p if p>=0.001 else '<0.001'),pos,n,lo,hi,np.round(seeds,4)))
print()
print('PANEL b -- printed values')
rows=[];ps=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_molor_rt'),('AP','ap_molor','ap_molor_rt')]:
        m,lo,hi,p,pos,n=nb(s[a].values-s[b].values); rows.append((lab,met,m,lo,hi,pos,n)); ps.append(p)
q=holm(np.array(ps))
for (lab,met,m,lo,hi,pos,n),qq in zip(rows,q):
    print('    %-9s %-5s mean %+.4f  CI [%+.4f,%+.4f]  Holm q %s  folds %d/%d'
          %(lab,met,m,lo,hi,('%.3f'%qq if qq>=0.001 else '<0.001'),pos,n))
print()
print('PANEL c -- printed values')
ST=json.load(open('strictness.json'))
for k,nm in [('pcm','PCM-RF pocket, 65 features'),('esm','MolOR full sequence')]:
    v=np.array(ST[k]['folds'])
    print('    %-28s mean %.3f  range %.3f-%.3f  distinct %d of %d  (n folds %d)'
          %(nm,v.mean(),v.min(),v.max(),ST[k]['distinct'],ST[k]['total'],len(v)))
