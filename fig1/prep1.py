"""Fig 1 data: cohort anatomy and what the marginal null actually separates."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
ri,ci=z['ridx'],z['cidx']; nR,nC=ri.max()+1,ci.max()+1
out={'n_pairs':int(len(ri)),'n_rec':int(len(np.unique(ri))),'n_cmp':int(len(np.unique(ci)))}
rd=np.bincount(ri); cd=np.bincount(ci); rd=rd[rd>0]; cd=cd[cd>0]
out['rec_degree']=rd.tolist(); out['cmp_degree']=cd.tolist()
out['rec_deg_median']=int(np.median(rd)); out['cmp_deg_median']=int(np.median(cd))
for lab in ['y_off','y_on']:
    y=z[lab].astype(float); out['prev_'+lab]=float(y.mean())
    pos,neg=[],[]
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(
                np.zeros((len(y),1)),y,ri):
            gm=y[tr].mean()
            pr=np.bincount(ri[tr],weights=y[tr],minlength=nR); tr_r=np.bincount(ri[tr],minlength=nR)
            pc=np.bincount(ci[tr],weights=y[tr],minlength=nC); tc=np.bincount(ci[tr],minlength=nC)
            pir=np.where(tr_r>0,pr/np.maximum(tr_r,1),gm); pic=np.where(tc>0,pc/np.maximum(tc,1),gm)
            s=pir[ri[te]]*pic[ci[te]]
            pos.append(s[y[te]==1]); neg.append(s[y[te]==0])
    P=np.concatenate(pos); N=np.concatenate(neg)
    # scores are a positive constant times the compound rate; report on the compound-rate scale
    out['null_pos_'+lab]=(P/P.max()).tolist()[:40000]
    out['null_neg_'+lab]=(N/P.max()).tolist()[:40000]
    out['null_pos_med_'+lab]=float(np.median(P/P.max())); out['null_neg_med_'+lab]=float(np.median(N/P.max()))
json.dump(out,open('fig1_data.json','w'))
print('pairs %d | receptors %d | compounds %d'%(out['n_pairs'],out['n_rec'],out['n_cmp']))
print('receptor degree: median %d, range %d-%d'%(out['rec_deg_median'],rd.min(),rd.max()))
print('compound degree: median %d, range %d-%d'%(out['cmp_deg_median'],cd.min(),cd.max()))
for lab in ['y_off','y_on']:
    print('%s prevalence %.4f | null score median pos %.3f neg %.3f'%(
        lab,out['prev_'+lab],out['null_pos_med_'+lab],out['null_neg_med_'+lab]))
