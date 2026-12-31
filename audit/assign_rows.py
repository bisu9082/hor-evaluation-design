"""Receptor features from each receptor's own sequence, in two tiers.
 tier 1  the authors' alignment contains a row the sequence supplies completely -> use that row
         (the matched-by-name row when it qualifies, otherwise the exact row found by search)
 tier 2  no such row -> anchor the sequence on its best-fitting row and read its own residues
Tier 1 involves no inference. The receptors whose exact row differs from their name-matched row
give a real-data test of the tier-2 procedure: anchoring them on the WRONG (name-matched) row
must recover the residues of the exact row."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,re,collections as C,importlib.util,sys,io,contextlib
src=open(_R+'/audit/rederive_anchored.py').read(); ns={}
exec(src[src.index('def embed'):src.index('z=np.load')],dict(np=np),ns); embed,read=ns['embed'],ns['read']; G=0.3
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
RID=[int(x) for x in z['RID']]; name=dict(zip(RID,[str(x) for x in np.load(_R+'/pcmrf_stat/rnames.npy',allow_pickle=True)]))
aln={};k=None;buf=[]
for line in open(_R+'/pcmrf/Sequence_alignment.fa'):
    line=line.strip()
    if line.startswith('>'):
        if k: aln[k]=''.join(buf)
        k=line[1:];buf=[]
    elif k: buf.append(line)
aln[k]=''.join(buf)
mr=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/main_receptors.csv',sep=';').set_index('id')
rm=pd.read_csv(_R+'/audit/row_match_check.csv').set_index('id'); coh=list(rm.index)
# ---- real-data validation of anchoring ----
t=rm[(~rm.own_is_best)&(rm.deficit_best==0)]; okc=tot=oks=0
for c in t.index:
    truth=aln[t.best[c]].upper(); got=read(mr.mutated_sequence[c],embed(aln[name[c]].upper(),mr.mutated_sequence[c],G)[0])
    m=sum(a==b for a,b in zip(got,truth)); okc+=m; tot+=len(truth); oks+=(m==len(truth))
val=dict(n=len(t),row_exact=int(oks),cell_rate=okc/tot); print('real-variant validation:',val)
# ---- assignment ----
out={}; tier=C.Counter()
for c in coh:
    s=mr.mutated_sequence[c]
    if rm.deficit_own[c]==0: out[c]=(aln[name[c]].upper(),'1a name-matched row exact',name[c])
    elif rm.deficit_best[c]==0: out[c]=(aln[rm.best[c]].upper(),'1b other row exact',rm.best[c])
    else:
        b=rm.best[c]; cols=read(s,embed(aln[b].upper(),s,G)[0]); out[c]=(cols,'2 anchored on best-fitting row',b)
    tier[out[c][1]]+=1
print(dict(tier))
TM=[f"{a:.2f}" for a in np.arange(132,166)/100]+[f"{a:.2f}" for a in np.arange(239,268)/100]+[f"{a:.2f}" for a in np.arange(325,356)/100]+[f"{a:.2f}" for a in np.arange(440,462)/100]+[f"EClII{i}" for i in range(1,24)]+[f"{a:.2f}" for a in np.arange(537,566)/100]+[f"{a:.2f}" for a in np.arange(632,657)/100]+[f"{a:.2f}" for a in np.arange(735,756)/100]
GR=json.load(open('/tmp/grantham.json')) if __import__('os').path.exists('/tmp/grantham.json') else None
if GR is None:
    txt=open(_R+'/pcmrf/grantham.R').read(); GR={}
    for nm,body in re.findall(r'(\w+)\s*<-\s*function\(res\)\s*\{\s*switch\(as\.character\(res\),(.*?)\n\}',txt,re.S): GR[nm]={k:float(v) for k,v in re.findall(r'"([A-Z])"\s*=\s*(-?[0-9.]+)',body)}
json.dump(GR,open(_R+'/audit/grantham.json','w'))
RC=[str(x) for x in z['RCOLS']]; spec=[re.match(r'Res(.+?)(Comp|Polar|Vol)$',c).groups() for c in RC]; p2c={p:i for i,p in enumerate(TM)}
rowof={int(a):int(b) for a,b in zip(z['rid'],z['ridx'])}; cs=sorted(rowof); assert cs==sorted(coh)
old=z['RFEAT'][[rowof[c] for c in cs]].astype(float); new=np.array([[GR[pr][out[c][0][p2c[p]]] for p,pr in spec] for c in cs])
t1=np.array([out[c][1].startswith('1a') for c in cs]); assert np.allclose(old[t1],new[t1])       # tier 1a must reproduce the stored table
sel=z['poc27_sel']; ch=~np.isclose(old,new).all(1); chp=~np.isclose(old[:,sel],new[:,sel]).all(1)
print('residue-table row changes: %d | pocket vector changes: %d'%(ch.sum(),chp.sum()))
np.save(_R+'/audit/residue398_rebuilt.npy',new); np.save(_R+'/audit/pocket65_rebuilt.npy',new[:,sel])
pd.DataFrame([dict(id=c,tier=out[c][1],row_used=out[c][2],name_matched_row=name[c]) for c in cs]).to_csv(_R+'/audit/assign_rows.csv',index=False)
json.dump(dict(validation=val,tiers=dict(tier),changed_residue=int(ch.sum()),changed_pocket=int(chp.sum())),open(_R+'/audit/assign_rows.json','w'),indent=1)
