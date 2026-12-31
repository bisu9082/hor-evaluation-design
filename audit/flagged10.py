"""Identify the cohort receptors whose own sequence disagrees with its matched alignment row
at more than ten of the 214 columns, and test whether another row fits them better."""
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
aln[k]=''.join(buf); ung={k:v.replace('-','').upper() for k,v in aln.items()}
mr=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/main_receptors.csv',sep=';').set_index('id')
J=json.load(open(_R+'/audit/rederive_anchored.json')); mm={int(k):v for k,v in J['mismatch'].items()}
rid=z['rid'].astype(int); npairs=C.Counter(rid.tolist()); yoff=z['y_off'].astype(int); yon=z['y_on'].astype(int)
coh=sorted(mm); flag=[c for c in coh if mm[c]>10]
rows=[]
for c in flag:
    s=mr.mutated_sequence[c]; own=name[c]
    sc=sorted(((len(r)-LCSseq.similarity(r,s),k) for k,r in ung.items()))          # columns of each row the sequence cannot supply
    best_def,best=sc[0]; own_def=len(ung[own])-LCSseq.similarity(ung[own],s)
    m=rid==c
    rows.append(dict(id=c,matched_row=own,seq_len=len(s),uniprot=mr.uniprot_id[c],mismatch_cols=mm[c],deficit_own=own_def,
                     best_row=best,deficit_best=best_def,best_is_own=(best==own),n_rows_tied=sum(1 for d,_ in sc if d==best_def),
                     pairs=npairs[c],pos_off=int(yoff[m].sum()),pos_on=int(yon[m].sum())))
d=pd.DataFrame(rows).sort_values('mismatch_cols',ascending=False); d.to_csv(_R+'/audit/flagged10.csv',index=False)
pd.set_option('display.width',250); print(d.to_string(index=False))
import json as _json
_rec=dict(flagged_receptors=len(d), pairs=int(d.pairs.sum()),
          positives_off=int(d.pos_off.sum()), positives_on=int(d.pos_on.sum()),
          truncated_receptors=int((d.seq_len<300).sum()),
          truncated_len_min=int(d.seq_len[d.seq_len<300].min()),
          truncated_len_max=int(d.seq_len[d.seq_len<300].max()),
          seq_len_min=int(d.seq_len.min()), seq_len_max=int(d.seq_len.max()))
_json.dump(_rec,open(_R+'/audit/flagged10.json','w'),indent=1)
print('recorded:', _rec)
allp=len(rid); fp=sum(npairs[c] for c in flag)
print('\nflagged receptors %d | their pairs %d of %d (%.2f%%) | positives OFF %d of %d, ON %d of %d'%(len(flag),fp,allp,100*fp/allp,d.pos_off.sum(),yoff.sum(),d.pos_on.sum(),yon.sum()))
# reference: how the remaining receptors with any mismatch are distributed
v=np.array([mm[c] for c in coh]); print('mismatch columns among all 699: 0:%d 1:%d 2-5:%d 6-10:%d >10:%d'%((v==0).sum(),(v==1).sum(),((v>=2)&(v<=5)).sum(),((v>=6)&(v<=10)).sum(),(v>10).sum()))
