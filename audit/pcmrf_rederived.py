"""PCM-RF layer two refitted with receptor features re-derived from each receptor's own
sequence (audit/pocket65_rebuilt.npy). Post hoc robustness analysis. The inner mtry search
is not repeated: each fold reuses the mtry its original run selected, so the only thing
that changes is the receptor block. --check refits with the ORIGINAL block instead and
must reproduce the stored AUROC, which validates the harness. Verified 2026-12-29 on
ec50_OFF seed 42 fold 0: AUROC 0.8502 against the stored 0.8502, and the marginal null
0.7622 against the stored 0.7621732, so the fold partition reproduces exactly."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,sys,time,argparse,os,sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score
assert sklearn.__version__=="1.5.2",sklearn.__version__
ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--out',default=_R+'/audit/pcmrf_exact76_by_receptor.csv'); ap.add_argument('--feat',default=_R+'/audit/pocket65_exact76.npy')
ap.add_argument('--bundle',default=_R+'/rebuild/pcmrf_bundle_v3.npz'); ap.add_argument('--ref',default=None); a=ap.parse_args()
# --check reproduces the MAIN arm, so it must read that arm's mtry. Pointing it at another
# arm's table refits with a different mtry and reports a mismatch that is not one.
if a.ref is None:
    a.ref = _R+'/final/pcmrf_main_by_receptor.csv' if a.check else _R+'/final/pcmrf_v2_by_receptor.csv'
z=np.load(a.bundle,allow_pickle=True); sel_src=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
rid,cid,ridx,cidx=z['rid'],z['cid'],z['ridx'],z['cidx']; sel=sel_src['poc27_sel']
old=z['RFEAT'][:,sel]
rowof={int(r):int(i) for r,i in zip(rid,ridx)}; coh=sorted(rowof)
R=old.copy().astype(float)
if not a.check:
    new=np.load(a.feat)
    for k,c in enumerate(coh): R[rowof[c]]=new[k]
gap=np.isnan(R[ridx]).any(1)                      # pairs of receptors with a gap in a pocket column
keep=~gap; print('pairs dropped for alignment gaps: %d (receptors %d)'%(gap.sum(),len(set(rid[gap]))),flush=True)
X=np.hstack([R[ridx],z['CFEAT'][cidx]]).astype(np.float32)
ref=pd.read_csv(a.ref).set_index(['label','seed','fold'])
done=pd.read_csv(a.out) if (os.path.exists(a.out) and not a.check) else pd.DataFrame()
rows=done.to_dict('records'); have={(r['label'],r['seed'],r['fold']) for r in rows}
def marg(ytr,rtr,ctr,rte,cte):
    g=ytr.mean(); pr=pd.Series(ytr).groupby(pd.Series(rtr)).mean(); pc=pd.Series(ytr).groupby(pd.Series(ctr)).mean()
    return pd.Series(rte).map(pr).fillna(g).values*pd.Series(cte).map(pc).fillna(g).values
t0=time.time(); n=0
for lab,y in {'ec50_OFF':z['y_off'],'ec50_ON':z['y_on']}.items():
    for seed in [42,0,1,7,2025]:
        # folds are generated on the FULL cohort so they are the folds of the main analysis
        for f,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,rid)):
            if (lab,seed,f) in have: continue
            if a.limit and n>=a.limit: break
            tr,te=tr[keep[tr]],te[keep[te]]; mt=int(ref.loc[(lab,seed,f),'mtry'])
            mu,sd=X[tr].mean(0),X[tr].std(0); sd[sd==0]=1
            m=RandomForestClassifier(n_estimators=1001,max_features=mt,n_jobs=-1,random_state=0).fit((X[tr]-mu)/sd,y[tr])
            pp=m.predict_proba((X[te]-mu)/sd)[:,list(m.classes_).index(1)]; nul=marg(y[tr],rid[tr],cid[tr],rid[te],cid[te])
            r=dict(label=lab,seed=seed,fold=f,n=len(te),mtry=mt,auroc_pcmrf=roc_auc_score(y[te],pp),auroc_null=roc_auc_score(y[te],nul),
                   ap_pcmrf=average_precision_score(y[te],pp),ap_null=average_precision_score(y[te],nul),
                   auroc_orig=ref.loc[(lab,seed,f),'auroc_pcmrf'],ap_orig=ref.loc[(lab,seed,f),'ap_pcmrf'])
            r['d_auroc']=r['auroc_pcmrf']-r['auroc_null']; r['d_ap']=r['ap_pcmrf']-r['ap_null']; rows.append(r); n+=1
            print('%s s%-4d f%d mtry %3d  AUROC %.4f (orig %.4f)  null %.4f  %.1f min'%(lab,seed,f,mt,r['auroc_pcmrf'],r['auroc_orig'],r['auroc_null'],(time.time()-t0)/60),flush=True)
            if not a.check: pd.DataFrame(rows).to_csv(a.out,index=False)
