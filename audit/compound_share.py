"""5a-1: where the compound vector sharing comes from, and the stereo-match counts, recomputed from source."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, collections, json, sklearn
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
# no fold is generated here, so the scikit-learn version is immaterial
b=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
C=b['CFEAT']; CID=b['CID']; cid=b['cid']; arow=b['C_AUTHORS_ROW']
P=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/pairs.csv',sep=';',usecols=['main_compounds_id','inchi_key','smiles'])
A=pd.read_csv(_R+'/pcmrf/Odorants_features.csv',usecols=['Odorant','CID','SMILES'])
A['ik']=[MolToInchiKey(Chem.MolFromSmiles(s)) for s in A.SMILES]
ours=P.drop_duplicates('main_compounds_id').set_index('main_compounds_id')
res=[]
for i,c in enumerate(CID):
    ik=str(ours.loc[int(c),'inchi_key']); mixture=' ' in ik or ik=='nan'
    a=A.ik[int(arow[i])]
    full=set(A.ik); conn=collections.Counter(k[:14] for k in A.ik)
    res.append(dict(mol=int(c),ik=ik,assigned_ik=a,row=int(arow[i]),
        any_full=ik in full, assigned_full=(ik==a), assigned_conn=(ik[:14]==a[:14]),
        n_conn_rows=conn[ik[:14]], n_ours_same_row=int((arow==arow[i]).sum())))
R=pd.DataFrame(res); R['in_cohort']=np.isin(CID,np.unique(cid))
out={}
out['table']=len(R); out['assigned_conn_match']=int(R.assigned_conn.sum())
out['stereo_exact_row_exists']=int(R.any_full.sum()); out['assigned_row_is_stereo_exact']=int(R.assigned_full.sum())
out['conn_only']=int((~R.any_full).sum()); out['exact_exists_but_other_row_assigned']=int((R.any_full&~R.assigned_full).sum())
Rc=R[R.in_cohort]
g=Rc.groupby('row'); sizes=g.size(); sh=sizes[sizes>1]
out['cohort']=len(Rc); out['rows_used']=int(len(sizes)); out['share_groups']=int(len(sh)); out['share_compounds']=int(sh.sum()); out['largest']=int(sh.max())
# what are the sharers: same connectivity among ours (stereoisomers of each other) or different molecules?
kinds=collections.Counter()
for r,grp in g:
    if len(grp)<2: continue
    kinds['same_connectivity' if grp.ik.str[:14].nunique()==1 else 'different_connectivity']+=len(grp)
out['sharers_by_kind']=dict(kinds)
# do the authors' full 3850-col rows collapse under the 175-col filter?
idx=np.where(R.in_cohort)[0]; v=collections.defaultdict(set)
for i in idx: v[C[i].tobytes()].add(int(arow[i]))
out['distinct_vectors']=len(v); out['vectors_spanning_two_rows']=sum(len(s)>1 for s in v.values())
# authors' own duplicates
AF=pd.read_csv(_R+'/pcmrf/Odorants_features.csv').iloc[:,3:].to_numpy()
out['authors_rows']=len(A); out['authors_distinct_full_vectors']=len({r.tobytes() for r in AF}); out['authors_distinct_connectivity']=int(A.ik.str[:14].nunique())
# pairs carried by sharers
sharer_mols=set(Rc[Rc.row.isin(sh.index)].mol); out['pairs_from_sharers']=int(np.isin(cid,list(sharer_mols)).sum()); out['pairs']=len(cid)
json.dump(out,open(_R+'/audit/compound_share.json','w'),indent=1); print(json.dumps(out,indent=1))
R.to_csv(_R+'/audit/compound_share_detail.csv',index=False)
print(Rc[Rc.row.isin(sh.index)].sort_values('row')[['mol','row','ik','assigned_ik']].head(14).to_string())
