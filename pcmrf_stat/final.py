import numpy as np, pandas as pd
from scipy import stats
rho=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+rho/(1-rho)); t=x.mean()/se
    h=stats.t.ppf(0.975,n-1)*se
    return dict(mean=x.mean(),sd=x.std(ddof=1),t=t,p=2*stats.t.sf(abs(t),n-1),
                lo=x.mean()-h,hi=x.mean()+h,pos=int((x>0).sum()),n=n,se=se)
def holm(ps):
    k=len(ps); o=np.argsort(ps); adj=np.empty(k); run=0.0
    for i,ix in enumerate(o):
        run=max(run,(k-i)*ps[ix]); adj[ix]=min(1.0,run)
    return adj

RT=pd.read_csv('molor_retrain_by_receptor.csv')       # layer 2 MolOR
PC=pd.read_csv('pcmrf_by_receptor.csv')               # layer 2 PCM-RF
L1=pd.read_csv('x3_molor_subset.csv')                 # layer 1 MolOR, same folds

key=['label','seed','fold']
M=L1[key+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
    RT[key+['auroc_molor_rt','ap_molor_rt','auroc_null','ap_null','epochs']],
    on=key,suffixes=('_L1','_L2')).merge(
    PC[key+['auroc_pcmrf','ap_pcmrf']],on=key)
print('matched folds %d | null identical: %s (max diff %.2e)'
      %(len(M), np.allclose(M.auroc_null_L1,M.auroc_null_L2,atol=1e-9),
        np.abs(M.auroc_null_L1-M.auroc_null_L2).max()))

print('\n=== 1. layer two, MolOR retrained, against the null ===')
rows=[];ps=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=RT[RT.label==lab]
    for met,a,b in [('AUROC','auroc_molor_rt','auroc_null'),('AP','ap_molor_rt','ap_null')]:
        r=nb(s[a].values-s[b].values); r.update(label=lab,metric=met,model=s[a].mean(),null=s[b].mean())
        rows.append(r); ps.append(r['p'])
R=pd.DataFrame(rows); R['q']=holm(np.array(ps))
print(R[['label','metric','model','null','mean','sd','pos','n','t','p','q','lo','hi']]
      .to_string(index=False,float_format=lambda v:f'{v:.4f}'))

print('\n=== 2. layer one minus layer two, same architecture, same folds ===')
rows=[];ps=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=M[M.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_molor_rt'),('AP','ap_molor','ap_molor_rt')]:
        r=nb(s[a].values-s[b].values); r.update(label=lab,metric=met,L1=s[a].mean(),L2=s[b].mean())
        rows.append(r); ps.append(r['p'])
G=pd.DataFrame(rows); G['q']=holm(np.array(ps))
print(G[['label','metric','L1','L2','mean','lo','hi','pos','t','p','q']]
      .to_string(index=False,float_format=lambda v:f'{v:.4f}'))

print('\n=== 3. TOST against the null, layer two MolOR ===')
for lab in ['ec50_OFF','ec50_ON']:
    s=RT[RT.label==lab]; x=(s.auroc_molor_rt-s.auroc_null).values; n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+rho/(1-rho))
    for Mg in (0.02,0.05):
        p=max(stats.t.sf((x.mean()+Mg)/se,n-1),stats.t.sf((Mg-x.mean())/se,n-1))
        print('  %s +-%.2f : p=%.4f %s'%(lab,Mg,p,'equivalent' if p<0.05 else 'not shown'))

print('\n=== 4. three models, one table (receptor split, 27,231 pairs, same folds) ===')
for lab in ['ec50_OFF','ec50_ON']:
    s=M[M.label==lab]
    print(' %s   null %.4f'%(lab,s.auroc_null_L1.mean()))
    for nm,c in [('MolOR, author weights','auroc_molor'),
                 ('MolOR, retrained here','auroc_molor_rt'),
                 ('PCM-RF, retrained here','auroc_pcmrf')]:
        d=s[c].values-s.auroc_null_L1.values; r=nb(d)
        print('   %-24s AUROC %.4f   d %+.4f [%+.4f,%+.4f]  p %.4f  pos %d/%d'
              %(nm,s[c].mean(),r['mean'],r['lo'],r['hi'],r['p'],r['pos'],r['n']))

print('\n=== 5. per-seed, layer two MolOR dAUROC ===')
print(RT.assign(d=RT.auroc_molor_rt-RT.auroc_null).groupby(['label','seed']).d.agg(['mean','std','count'])
      .round(4).to_string())
print('\nepochs used: mean %.1f, min %d, max %d'%(RT.epochs.mean(),RT.epochs.min(),RT.epochs.max()))
