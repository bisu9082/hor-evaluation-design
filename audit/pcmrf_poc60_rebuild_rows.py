import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, glob, os
from sklearn.metrics import roc_auc_score, average_precision_score

D='/mnt/user-data/uploads/k9_package/pairs_poc60_k9'
rows=[]
for f in sorted(glob.glob(os.path.join(D,'*.npz'))):
    z=np.load(f, allow_pickle=True)
    y=z['y']; s=z['score']; nl=z['null']
    rows.append(dict(
        label=str(z['label']), split='by_receptor',
        seed=int(z['seed']), fold=int(z['fold']), n=int(y.size), mtry=int(z['mtry']),
        auroc_pcmrf=roc_auc_score(y,s), auroc_null=roc_auc_score(y,nl),
        ap_pcmrf=average_precision_score(y,s), ap_null=average_precision_score(y,nl)))
df=pd.DataFrame(rows)
df['d_auroc']=df.auroc_pcmrf-df.auroc_null
df['d_ap']=df.ap_pcmrf-df.ap_null
df=df.sort_values(['label','seed','fold']).reset_index(drop=True)
df.to_csv(_R+'/audit/pcmrf_poc60_by_receptor.csv', index=False)
print('rebuilt rows:', len(df))

# cross-check against the 47 rows the run itself wrote
old=pd.read_csv('/mnt/user-data/uploads/k9_package/pcmrf_poc60_k9_by_receptor.csv')
print('csv rows:', len(old))
m=old.merge(df, on=['label','seed','fold'], suffixes=('_csv','_new'))
print('matched:', len(m))
for c in ['auroc_pcmrf','auroc_null','ap_pcmrf','ap_null','d_auroc','d_ap']:
    diff=(m[c+'_csv']-m[c+'_new']).abs().max()
    print(f'  max|{c} diff| = {diff:.3e}')
print('mtry agree:', (m.mtry_csv==m.mtry_new).all(), ' n agree:', (m.n_csv==m.n_new).all())

missing=df.merge(old[['label','seed','fold']], on=['label','seed','fold'], how='left', indicator=True)
missing=missing[missing._merge=='left_only']
print('\nrows restored from npz (absent from the run CSV):')
print(missing[['label','seed','fold','mtry','auroc_pcmrf','auroc_null','d_auroc','d_ap']].to_string(index=False))
