import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy import stats

z=np.load('pcmrf_bundle.npz',allow_pickle=True)
rid,cid=z['rid'],z['cid']
LAB={'ec50_OFF':z['y_off'],'ec50_ON':z['y_on']}
n=len(rid)

m=pd.read_csv('c2_molor_weighted_scores.csv')
m['r']=m.seq_id.str.replace('s_','').astype(int)
m['c']=m.mol_id.str.replace('m_','').astype(int)
smap=dict(zip(zip(m.r,m.c),m.molor_score))
sc=np.array([smap.get((r,c),np.nan) for r,c in zip(rid,cid)])
print('subset pairs %d, MolOR scored %d, missing %d'%(n,np.isfinite(sc).sum(),(~np.isfinite(sc)).sum()))
ok=np.isfinite(sc)

def marg(ytr,rtr,ctr,rte,cte):
    g=ytr.mean()
    pr=pd.Series(ytr).groupby(pd.Series(rtr)).mean(); pc=pd.Series(ytr).groupby(pd.Series(ctr)).mean()
    return pd.Series(rte).map(pr).fillna(g).values*pd.Series(cte).map(pc).fillna(g).values

X=np.zeros((n,1))
rows=[]
for lab,y in LAB.items():
    for seed in [42,0,1,7,2025]:
        for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,rid)):
            yte=y[te]
            if yte.sum()<1 or (yte==0).sum()<1: continue
            nul=marg(y[tr],rid[tr],cid[tr],rid[te],cid[te])
            k=ok[te]
            rows.append(dict(label=lab,seed=seed,fold=f,n=k.sum(),
                auroc_molor=roc_auc_score(yte[k],sc[te][k]), auroc_null=roc_auc_score(yte[k],nul[k]),
                ap_molor=average_precision_score(yte[k],sc[te][k]), ap_null=average_precision_score(yte[k],nul[k])))
D=pd.DataFrame(rows)
D['d_auroc']=D.auroc_molor-D.auroc_null; D['d_ap']=D.ap_molor-D.ap_null
D.to_csv('x3_molor_subset.csv',index=False)

rho=0.25
def nb(x):
    x=np.asarray(x,float); nn=len(x)
    se=x.std(ddof=1)*np.sqrt(1.0/nn+rho/(1-rho)); t=x.mean()/se
    return x.mean(),x.std(ddof=1),t,2*stats.t.sf(abs(t),nn-1),int((x>0).sum()),nn,se

print('\n=== MolOR(weighted) on the 27,231-pair PCM-RF subset, same receptor folds ===')
out=[]
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]
    for met,col in [('AUROC','d_auroc'),('AP','d_ap')]:
        mu,sd,t,p,pos,nn,se=nb(s[col])
        h=stats.t.ppf(0.975,nn-1)*se
        out.append(dict(label=lab,metric=met,molor=s['auroc_molor'].mean() if met=='AUROC' else s['ap_molor'].mean(),
                        null=s['auroc_null'].mean() if met=='AUROC' else s['ap_null'].mean(),
                        mean=mu,sd=sd,pos=pos,t=t,p=p,lo=mu-h,hi=mu+h))
O=pd.DataFrame(out)
pd.set_option('display.width',220)
print(O.to_string(index=False,float_format=lambda v:f'{v:.4f}'))
