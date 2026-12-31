import numpy as np, pandas as pd
from natstyle import *
from scipy import stats
import matplotlib.pyplot as plt

B=pd.read_csv('pcmrf_by_receptor.csv')
M=pd.read_csv('layer_compare.csv')
rho=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+rho/(1-rho))
    return x.mean(), stats.t.ppf(0.975,n-1)*se, 2*stats.t.sf(abs(x.mean()/se),n-1)

CN='#4C72B0'; CM='#C44E52'; CG='#8C8C8C'; CK='#1a1a1a'
rs=np.random.RandomState(7)
import json
ST=json.load(open('strictness.json'))
fig=plt.figure(figsize=(W2,112*MM))
gs=fig.add_gridspec(2,2,wspace=0.30,hspace=0.46,
                    left=0.078,right=0.975,top=0.915,bottom=0.075)

def swarm(ax,i,v,c):
    ax.scatter(np.full(len(v),i)+rs.uniform(-0.13,0.13,len(v)),v,s=5,
               facecolor=c,edgecolor='none',alpha=0.7,zorder=3)

# a  PCM-RF minus null, per fold
ax=fig.add_subplot(gs[0,0])
for i,lab in enumerate(['ec50_OFF','ec50_ON']):
    v=B[B.label==lab].d_auroc.values; swarm(ax,i,v,CN)
    m,h,p=nb(v); ax.errorbar(i,m,yerr=h,fmt='o',ms=3.4,color=CK,lw=0.8,capsize=2.0,zorder=4)
    ax.text(i,0.113,'$P$ = %.2f'%p,ha='center',va='top',fontsize=5.5)
ax.axhline(0,color=CG,lw=0.5,ls=(0,(3,2)),zorder=1)
ax.set_xticks([0,1]); ax.set_xticklabels(['ec50 off','ec50 on'])
ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.08,0.12)
ax.set_ylabel('$\\Delta$AUROC, PCM-RF $-$ null')
ax.set_title('Retrained model against the null',fontsize=6.0,pad=10)
panel(ax,'a')

# b  layer one minus layer two, per fold
ax=fig.add_subplot(gs[0,1])
for i,lab in enumerate(['ec50_OFF','ec50_ON']):
    s=M[M.label==lab]; v=s.auroc_molor.values-s.auroc_pcmrf.values
    swarm(ax,i,v,CM)
    m,h,p=nb(v); ax.errorbar(i,m,yerr=h,fmt='o',ms=3.4,color=CK,lw=0.8,capsize=2.0,zorder=4)
    if p<1e-3:
        e=int(np.floor(np.log10(p))); mant=p/10**e
        lbl='$P$ = %.0f $\\times$ 10$^{%d}$'%(mant,e)
    else:
        lbl='$P$ = %.2f'%p
    ax.text(i,0.212,lbl,ha='center',va='top',fontsize=5.5)
ax.axhline(0,color=CG,lw=0.5,ls=(0,(3,2)),zorder=1)
ax.set_xticks([0,1]); ax.set_xticklabels(['ec50 off','ec50 on'])
ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.12,0.23)
ax.set_ylabel('AUROC, author weights $-$ retrained')
ax.set_title('Weights fitted elsewhere against weights fitted here',fontsize=6.0,pad=10)
panel(ax,'b')

# c  label convention, every fold
ax=fig.add_subplot(gs[1,0])
series=[('MolOR','auroc_molor','auroc_molor',CM),
        ('PCM-RF','auroc_pcmrf','auroc_pcmrf',CN),
        ('null','auroc_null_L1','auroc_null_L1',CG)]
off=M[M.label=='ec50_OFF'].sort_values(['seed','fold']).reset_index(drop=True)
on =M[M.label=='ec50_ON' ].sort_values(['seed','fold']).reset_index(drop=True)
xo,xn=0.0,1.0
for nm,c0,c1,c in series:
    for k in range(len(off)):
        ax.plot([xo,xn],[off[c0][k],on[c1][k]],color=c,lw=0.3,alpha=0.30,zorder=2)
    m0,m1=off[c0].mean(),on[c1].mean()
    ax.plot([xo,xn],[m0,m1],color=c,lw=1.6,marker='o',ms=3.6,zorder=4)
    ax.annotate(nm,(xn,m1),xytext=(6,{'MolOR':9,'PCM-RF':0,'null':-9}[nm]),
                textcoords='offset points',va='center',ha='left',fontsize=5.5,color=c,
                arrowprops=dict(arrowstyle='-',lw=0.35,color=c,shrinkA=0.5,shrinkB=1.5)
                if nm!='PCM-RF' else None)
    txt=('%+.3f'%(m1-m0)).replace('-','\u2212')
    ax.annotate(txt,(0.42,m0+(m1-m0)*0.42),xytext=(0,{'MolOR':8,'PCM-RF':7,'null':-9}[nm]),
                textcoords='offset points',ha='center',fontsize=5.0,color=c)
ax.set_xticks([0,1]); ax.set_xticklabels(['ec50 off','ec50 on'])
ax.set_xlim(-0.12,1.34); ax.set_ylim(0.50,1.00)
ax.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0])
ax.set_ylabel('AUROC, receptor split')
ax.set_title('Label convention, all 25 folds',fontsize=6.0,pad=10)
panel(ax,'c')

# d  the same split is strict for one representation and not the other
ax=fig.add_subplot(gs[1,1])
for i,(k,nm,c) in enumerate([('pcm','PCM-RF\npocket, 65 features',CN),
                             ('esm','MolOR\nfull sequence',CM)]):
    v=np.array(ST[k]['folds']); swarm(ax,i,v,c)
    ax.errorbar(i,v.mean(),yerr=v.std(ddof=1),fmt='o',ms=3.4,color=CK,lw=0.8,capsize=2.0,zorder=4)
    ax.text(i,0.845,'%d of %d\ndistinct inputs'%(ST[k]['distinct'],ST[k]['total']),
            ha='center',va='top',fontsize=5.5,color=c)
    dy,va=(-0.085,'top') if v.mean()>0.1 else (0.055,'bottom')
    ax.text(i,v.mean()+dy,'%.3f'%v.mean(),ha='center',va=va,fontsize=5.5,color=CK)
ax.set_xticks([0,1]); ax.set_xticklabels(['PCM-RF\npocket, 65 features','MolOR\nfull sequence'])
ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.04,0.88)
ax.set_ylabel('test pairs whose receptor has an\ninput-identical twin in training')
ax.set_title('The same receptor-grouped split, two representations',fontsize=6.0,pad=10)
for t in ax.get_xticklabels(): t.set_fontsize(5.5)
panel(ax,'d')

save(fig,'natfig_layer2')
print('saved')
