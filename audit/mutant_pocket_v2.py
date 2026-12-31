"""Near-duplicate receptor sequences in the cohort, by edit distance (substitutions,
insertions and deletions), their pocket-vector identity and their separation by the folds."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,collections as C,json,sys
from rapidfuzz.distance import Levenshtein as Lv
from sklearn.model_selection import StratifiedGroupKFold
import sklearn; assert sklearn.__version__=="1.5.2", sklearn.__version__
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
rid=z['rid'].astype(int); ridx=z['ridx'].astype(int); RF=z['RFEAT']; P=RF[:,z['poc27_sel']]
y={'ec50_OFF':z['y_off'].astype(int),'ec50_ON':z['y_on'].astype(int)}
row={int(r):int(i) for r,i in zip(rid,ridx)}; coh=sorted(row)
d=pd.read_csv(_R+'/bundle/c2_pairs_ec50_ON.csv',sep=';')
seq={int(s.split('_')[1]):q for s,q in zip(d.seq_id,d.mutated_Sequence)}
T=5; near=[]; n=len(coh)
for i in range(n):
    a=seq[coh[i]]
    for j in range(i+1,n):
        b=seq[coh[j]]
        if abs(len(a)-len(b))>T: continue
        h=Lv.distance(a,b,score_cutoff=T)
        if 0<h<=T: near.append((coh[i],coh[j],h,len(a)==len(b)))
inv=set(x for p in near for x in p[:2])
same=sum(np.array_equal(P[row[a]],P[row[b]]) for a,b,_,_ in near)
samefull=sum(np.array_equal(RF[row[a]],RF[row[b]]) for a,b,_,_ in near)
out=dict(pairs_total=n*(n-1)//2,near_pairs=len(near),equal_length=sum(e for *_,e in near),
         with_indel=sum(not e for *_,e in near),receptors=len(inv),
         by_distance=dict(sorted(C.Counter(h for _,_,h,_ in near).items())),
         identical_pocket65=int(same),identical_residue398=int(samefull))
tot=split=0; perfold=[]
for lab in y:
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(rid,y[lab],rid):
            te_g=set(rid[te]); s=sum((a in te_g)!=(b in te_g) for a,b,_,_ in near)
            # test receptors that have a near-duplicate left in training
            tr_g=set(rid[tr]); nb=C.defaultdict(set)
            for a,b,_,_ in near: nb[a].add(b); nb[b].add(a)
            hit=sum(1 for r in te_g if nb[r]&tr_g)
            rows=np.isin(rid[te],[r for r in te_g if nb[r]&tr_g]).mean()
            perfold.append((lab,s/len(near),hit/len(te_g),rows)); split+=s; tot+=len(near)
out['pairs_separated']=split/tot
for lab in y:
    v=np.array([p[1:] for p in perfold if p[0]==lab])
    out[lab]=dict(test_receptors_with_variant_in_train=[v[:,1].mean(),v[:,1].min(),v[:,1].max()],
                  test_rows_with_variant_in_train=[v[:,2].mean(),v[:,2].min(),v[:,2].max()])
json.dump(out,open(_R+'/audit/mutant_pocket_v2.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
