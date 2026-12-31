"""For every cohort receptor: is there an alignment row that its own sequence supplies more
completely than the row it is matched to by name?  deficit = row columns the sequence lacks."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,collections as C
from rapidfuzz.distance import LCSseq
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
RID=[int(x) for x in z['RID']]; name=dict(zip(RID,[str(x) for x in np.load(_R+'/pcmrf_stat/rnames.npy',allow_pickle=True)]))
aln={};k=None;buf=[]
for line in open(_R+'/pcmrf/Sequence_alignment.fa'):
    line=line.strip()
    if line.startswith('>'):
        if k: aln[k]=''.join(buf)
        k=line[1:];buf=[]
    elif k: buf.append(line)
aln[k]=''.join(buf); ung={k:v.replace('-','').upper() for k,v in aln.items()}; keys=list(ung)
mr=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/main_receptors.csv',sep=';').set_index('id')
coh=sorted(set(int(x) for x in z['rid'])); rows=[]
for c in coh:
    s=mr.mutated_sequence[c]; own=name[c]; d=np.array([len(ung[k])-LCSseq.similarity(ung[k],s) for k in keys])
    do=int(d[keys.index(own)]); b=int(d.min()); ties=[keys[i] for i in np.where(d==b)[0]]
    rows.append(dict(id=c,own=own,deficit_own=do,deficit_best=b,own_is_best=(do==b),best=ties[0] if do>b else own,n_tied=len(ties),seq_len=len(s),
                     same_vector=bool(do>b and aln[ties[0]].upper()==aln[own].upper())))
d=pd.DataFrame(rows); d.to_csv(_R+'/audit/row_match_check.csv',index=False)
w=d[~d.own_is_best]
print('receptors %d | matched row is (one of) the best-fitting: %d | a different row fits strictly better: %d'%(len(d),d.own_is_best.sum(),len(w)))
print('of those %d: better row fits exactly (deficit 0): %d | improvement in columns: median %.0f, max %d'%(len(w),(w.deficit_best==0).sum(),(w.deficit_own-w.deficit_best).median(),(w.deficit_own-w.deficit_best).max()))
print('short sequences (<290 aa): %d of 699; among receptors with deficit_own>10: %d of %d'%((d.seq_len<290).sum(),((d.deficit_own>10)&(d.seq_len<290)).sum(),(d.deficit_own>10).sum()))
pd.set_option('display.width',220); print(w.sort_values('deficit_own',ascending=False).head(25).to_string(index=False))
json.dump(dict(n=len(d),own_best=int(d.own_is_best.sum()),better_exists=int(len(w)),better_exact=int((w.deficit_best==0).sum())),open(_R+'/audit/row_match_check.json','w'))
