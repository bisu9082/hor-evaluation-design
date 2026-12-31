"""Does each cohort receptor's assigned alignment row agree with its own M2OR sequence?
deficit = len(row) - LCS(row, sequence): number of alignment residues the sequence does not carry."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,collections as C,json
from rapidfuzz.distance import LCSseq
r=[str(x) for x in np.load(_R+'/pcmrf_stat/rnames.npy',allow_pickle=True)]
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True); RID=[int(x) for x in z['RID']]; name=dict(zip(RID,r))
aln={}; k=None
for line in open(_R+'/pcmrf/Sequence_alignment.fa'):
    line=line.strip()
    if line.startswith('>'): k=line[1:]; aln[k]=''
    elif k: aln[k]+=line
mr=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/main_receptors.csv',sep=';').set_index('id')
coh=sorted(set(int(x) for x in z['rid'])); cnt=C.Counter(name[c] for c in coh)
rows=[]
for c in coh:
    a=aln[name[c]].replace('-','').upper(); b=mr.mutated_sequence[c]
    rows.append((c,name[c],cnt[name[c]],len(a),len(a)-LCSseq.similarity(a,b)))
d=pd.DataFrame(rows,columns=['id','row','n_on_row','rowlen','deficit'])
out=dict(n=len(d),rows_used=int(d.row.nunique()),deficit0=int((d.deficit==0).sum()),
         deficit_dist={int(k):int(v) for k,v in d.deficit.value_counts().sort_index().items()},
         shared_rows_seqs=int((d.n_on_row>1).sum()),
         shared_deficit0=int(((d.n_on_row>1)&(d.deficit==0)).sum()),
         single_deficit0=int(((d.n_on_row==1)&(d.deficit==0)).sum()),single=int((d.n_on_row==1).sum()))
# within a shared row: how many member sequences are NOT faithful to the row
g=d[d.n_on_row>1].groupby('row').deficit.apply(lambda s:int((s>0).sum()))
out['shared_rows']=int(len(g)); out['shared_rows_all_faithful']=int((g==0).sum()); out['shared_rows_with_unfaithful_member']=int((g>0).sum())
d.to_csv(_R+'/audit/feature_fidelity.csv',index=False)
json.dump(out,open(_R+'/audit/feature_fidelity.json','w'),indent=1); print(json.dumps(out,indent=1))
