"""Data for Supplementary Fig. 1: receptor-representation twin rates at three levels of
receptor-to-row matching, and the PCM-RF sensitivity refit. Pinned folds."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,sklearn
from sklearn.model_selection import StratifiedGroupKFold
assert sklearn.__version__=="1.5.2", "folds only reproduce on scikit-learn 1.5.2, got "+sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True); rid,ridx=z['rid'],z['ridx']
rowof={int(r):int(i) for r,i in zip(rid,ridx)}; coh=sorted(rowof); pos={c:k for k,c in enumerate(coh)}; e=np.array([pos[int(r)] for r in rid])
a=pd.read_csv(_R+'/audit/assign_rows.csv').set_index('id'); t2=np.array([a.tier[c].startswith('2') for c in coh]); t1b=np.array([a.tier[c].startswith('1b') for c in coh])
old=z['RFEAT'][[rowof[c] for c in coh]].astype(float); new=np.load(_R+'/audit/residue398_rebuilt.npy'); sel=z['poc27_sel']
mid=new.copy(); mid[t2]=old[t2]
assert np.isclose(old[~t2&~t1b],new[~t2&~t1b]).all()
LEV=[('name-matched',old),('exact rows',mid),('exact rows + own sequence',new)]
out={'tiers':dict(name_exact=int((~t2&~t1b).sum()),other_exact=int(t1b.sum()),none=int(t2.sum())),'twin':{}}
for rep,cols in [('pocket',sel),('residue table',slice(None))]:
    for lev,M in LEV:
        Mk=np.round(M[:,cols],4); _,inv,cnt=np.unique(Mk,axis=0,return_inverse=True,return_counts=True)
        r=dict(distinct=int(len(cnt)),shared=int(cnt[cnt>1].sum()),largest=int(cnt.max()))
        for lab in ['y_off','y_on']:
            y=z[lab]; tw=[]
            for seed in [42,0,1,7,2025]:
                for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,rid):
                    tw.append(float(np.isin(inv[e[te]],np.unique(inv[e[tr]])).mean()))
            r[lab]=tw
        out['twin'][f'{rep}|{lev}']=r
        print('%-14s %-28s distinct %d shared %d | OFF %.3f ON %.3f'%(rep,lev,r['distinct'],r['shared'],np.mean(r['y_off']),np.mean(r['y_on'])))
s=pd.read_csv(_R+'/audit/pcmrf_exact76_by_receptor.csv'); assert len(s)==50
out['refit']={lab:dict(main=g.auroc_orig.tolist(),corrected=g.auroc_pcmrf.tolist(),null=g.auroc_null.tolist()) for lab,g in s.groupby('label')}
out['refit_stats']=json.load(open(_R+'/audit/pcmrf_exact76_stats.json'))
# the residue-subset refit (S18): the 60-position subset on the same pinned folds
p60=pd.read_csv(_R+'/audit/pcmrf_poc60_by_receptor.csv'); assert len(p60)==50
mainrun=pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv')
mm=p60.merge(mainrun,on=['label','seed','fold'],suffixes=('','_main')); assert len(mm)==50
assert np.abs(mm.auroc_null-mm.auroc_null_main).max()<1e-12, 'poc60 folds differ from the main run'
assert (mm.n==mm.n_main).all()
out['refit60']={lab:dict(main=g.auroc_pcmrf_main.tolist(),subset=g.auroc_pcmrf.tolist())
                for lab,g in mm.groupby('label')}
out['refit60_stats']=json.load(open(_R+'/audit/pcmrf_poc60_stats.json'))
print('refit60 folds per label:', {k:len(v['main']) for k,v in out['refit60'].items()})
json.dump(out,open(_R+'/figS1/figS1_data.json','w'))
