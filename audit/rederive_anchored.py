"""Re-derive receptor features from each receptor's OWN sequence by anchoring the sequence
on the alignment row it is matched to (same gene name).

A row is the receptor's sequence with whole alignment columns removed, so the row embeds in
the sequence as an ordered set of positions. For a sequence that differs from the row we
find the embedding that minimises  mismatches + G * breaks  (a break is a jump between
consecutive row positions), then read the sequence's own residue at every column.

Validation: sequences whose row embeds exactly (known answer) are mutated in silico with
substitutions, insertions and deletions and the procedure must recover the mutated residues."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np,pandas as pd,json,collections as C,sys
AA='ACDEFGHIKLMNPQRSTVWY'
def embed(row,seq,G):
    L,N=len(row),len(seq); r=np.frombuffer(row.encode(),dtype='S1'); s=np.frombuffer(seq.encode(),dtype='S1')
    INF=1e9; D=np.full((L,N),INF); B=np.zeros((L,N),dtype=np.int32)
    D[0]=(s!=r[0]).astype(float); B[0]=-1
    for i in range(1,L):
        prev=D[i-1]; mis=(s!=r[i]).astype(float)
        cont=np.concatenate(([INF],prev[:-1]))                       # p-1
        pm=np.minimum.accumulate(prev); arg=np.zeros(N,dtype=np.int32)
        # argmin of prefix up to p-2
        best=INF; bi=0; pmv=np.full(N,INF)
        idx=np.arange(N); run=np.minimum.accumulate(prev)
        # positions of running argmin
        am=np.zeros(N,dtype=np.int32); cur=0
        for p in range(N):
            if prev[p]<prev[cur]: cur=p
            am[p]=cur
        jump=np.concatenate(([INF,INF],run[:-2]))+G; jarg=np.concatenate(([0,0],am[:-2]))
        take=cont<=jump
        D[i]=mis+np.where(take,cont,jump); B[i]=np.where(take,idx-1,jarg)
    p=int(np.argmin(D[-1])); cost=float(D[-1,p]); pos=[p]
    for i in range(L-1,0,-1): p=int(B[i,p]); pos.append(p)
    pos=pos[::-1]; return pos,cost
def read(seq,pos): return ''.join(seq[p] for p in pos)

z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
RID=[int(x) for x in z['RID']]; r=[str(x) for x in np.load(_R+'/pcmrf_stat/rnames.npy',allow_pickle=True)]; name=dict(zip(RID,r))
aln={};k=None;buf=[]
for line in open(_R+'/pcmrf/Sequence_alignment.fa'):
    line=line.strip()
    if line.startswith('>'):
        if k: aln[k]=''.join(buf)
        k=line[1:];buf=[]
    elif k: buf.append(line)
aln[k]=''.join(buf)
mr=pd.read_csv('/mnt/user-data/uploads/biglongold/data/m2or/main_receptors.csv',sep=';').set_index('id')
rowof={int(a):int(b) for a,b in zip(z['rid'],z['ridx'])}; coh=sorted(rowof)
ff=pd.read_csv(_R+'/audit/feature_fidelity.csv').set_index('id')

# ---------- validation on known-answer sequences ----------
faith=[c for c in coh if ff.deficit[c]==0]; defs=ff.deficit[[c for c in coh if 0<ff.deficit[c]<=10]].values
def validate(ids,G,seed):
    rng=np.random.default_rng(seed); okc=totc=oks=n=base=0; by=C.defaultdict(lambda:[0,0])
    for c in ids:
        row=aln[name[c]].upper(); seq=mr.mutated_sequence[c]; pos,_=embed(row,seq,G)
        if read(seq,pos)!=row: base+=1; continue                  # unmutated known answer not recovered
        truth=list(row); s=list(seq); kind=str(rng.choice(['sub','sub','sub','ins','del'])); kk=int(rng.choice(defs))
        for q in rng.choice(len(pos),size=min(kk,len(pos)),replace=False):
            new=str(rng.choice([a for a in AA if a!=s[pos[q]]])); s[pos[q]]=new; truth[q]=new
        cov=set(pos); free=[q for q in range(len(s)) if q not in cov]
        if kind=='ins' and free: s.insert(int(rng.choice(free)),str(rng.choice(list(AA))))
        if kind=='del' and free: del s[int(rng.choice(free))]
        got=read(''.join(s),embed(row,''.join(s),G)[0]); m=sum(a==b for a,b in zip(got,truth))
        okc+=m; totc+=len(truth); e=(m==len(truth)); oks+=e; n+=1; by[kind][0]+=int(e); by[kind][1]+=1
    return dict(G=G,n=n,unmutated_not_recovered=base,exact_rate=oks/max(n,1),cell_rate=okc/max(totc,1),by_kind=dict(by))
half=len(faith)//2; tune,hold=faith[:half],faith[half:]
grid=[validate(tune,g,1) for g in (0.02,0.1,0.3,0.6)]
for g in grid: print('tune',json.dumps(g))
best=max(grid,key=lambda d:(d['exact_rate']-d['unmutated_not_recovered']/len(tune)))
G=best['G']; val=validate(hold,G,2); print('HELD-OUT validation:',json.dumps(val))

# ---------- apply to the cohort ----------
res={}
for c in coh:
    row=aln[name[c]].upper(); seq=mr.mutated_sequence[c]; pos,cost=embed(row,seq,G); col=read(seq,pos)
    res[c]=dict(cols=col,mismatch=sum(a!=b for a,b in zip(col,row)),cost=cost)
mm=np.array([res[c]['mismatch'] for c in coh])
print('cohort: mismatching columns per receptor  0:%d  1-5:%d  6-10:%d  >10:%d'%((mm==0).sum(),((mm>0)&(mm<=5)).sum(),((mm>5)&(mm<=10)).sum(),(mm>10).sum()))
json.dump(dict(validation=val,tuning=grid,G=G,cols={str(c):res[c]['cols'] for c in coh},mismatch={str(c):int(res[c]['mismatch']) for c in coh}),open(_R+'/audit/rederive_anchored.json','w'))
