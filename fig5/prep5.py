"""Fig 5 data: rho sensitivity, per-seed consistency, and the scikit-learn
version divergence. All three recomputed from the per-fold score files."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, json
from scipy import stats
S=_R+'/pcmrf_stat/'
RT=pd.read_csv(S+'molor_retrain_by_receptor.csv'); L1=pd.read_csv(S+'x3_molor_subset.csv')
PC=pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv'); k=['label','seed','fold']
D=L1[k+['auroc_molor','auroc_null']].merge(RT[k+['auroc_molor_rt']],on=k).merge(
   PC[k+['auroc_pcmrf']],on=k)
assert len(D)==50
CELLS=[('PCM-RF, refit','auroc_pcmrf'),('MolOR, refit','auroc_molor_rt'),
       ('MolOR, published','auroc_molor')]
def P(x,rho):
    x=np.asarray(x,float); n=len(x); se=x.std(ddof=1)*np.sqrt(1/n+rho/(1-rho))
    return 2*stats.t.sf(abs(x.mean()/se),n-1)
out={'rho_grid':list(np.round(np.arange(0,0.76,0.025),3)),'cells':{},'seeds':{}}
for lab in ['ec50_OFF','ec50_ON']:
    s=D[D.label==lab]
    for nm,c in CELLS:
        d=(s[c]-s.auroc_null).values
        out['cells']['%s | %s'%(nm,lab)]=[float(P(d,r)) for r in out['rho_grid']]
        out['seeds']['%s | %s'%(nm,lab)]=[float(v) for v in
            s.assign(_d=d).groupby('seed')._d.mean().values]
# scikit-learn divergence, recomputed in the audit
a=json.load(open(_R+'/audit/n152.json')); b=json.load(open(_R+'/audit/n191.json'))
fa=json.load(open(_R+'/audit/f152.json')); fb=json.load(open(_R+'/audit/f191.json'))
out['sk']={'v_old':a['v'],'v_new':b['v'],
  'null_old':a['auroc']['y_off']+a['auroc']['y_on'],
  'null_new':b['auroc']['y_off']+b['auroc']['y_on'],
  'size_old':fa['sizes']['y_off']+fa['sizes']['y_on'],
  'size_new':fb['sizes']['y_off']+fb['sizes']['y_on']}
json.dump(out,open('fig5_data.json','w'))
sk=out['sk']; dn=np.abs(np.array(sk['null_old'])-np.array(sk['null_new']))
ds=np.abs(np.array(sk['size_old'])-np.array(sk['size_new']))
print('rho grid %d points | cells %d'%(len(out['rho_grid']),len(out['cells'])))
print('sklearn %s vs %s: max |d null AUROC| %.4f | max |d fold size| %d | folds differing %d/100'
      %(sk['v_old'],sk['v_new'],dn.max(),ds.max(),(ds>0).sum()))
for key in ['PCM-RF, refit | ec50_OFF','PCM-RF, refit | ec50_ON']:
    v=out['seeds'][key]; print('%-28s seeds %s  positive %d/5'%(key,
        ' '.join('%+.3f'%x for x in v),sum(1 for x in v if x>0)))
