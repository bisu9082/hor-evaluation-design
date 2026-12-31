import numpy as np, pandas as pd
from natstyle import *
from scipy import stats
import matplotlib.pyplot as plt

B=pd.read_csv('pcmrf_by_receptor.csv')
A=pd.read_csv('x3_molor_subset.csv')
rho=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+rho/(1-rho))
    h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),h,2*stats.t.sf(abs(x.mean()/se),n-1)

CN='#4C72B0'; CM='#C44E52'; CG='#8C8C8C'
fig=plt.figure(figsize=(W2,62*MM))
gs=fig.add_gridspec(1,3,width_ratios=[1.05,1.0,1.15],wspace=0.42,
                    left=0.075,right=0.975,top=0.855,bottom=0.145)

# a  fold-level delta, PCM-RF
ax=fig.add_subplot(gs[0,0])
for i,(lab,nm) in enumerate([('ec50_OFF','ec50 off'),('ec50_ON','ec50 on')]):
    d=B[B.label==lab].d_auroc.values
    x=np.full(len(d),i)+np.random.RandomState(7).uniform(-0.13,0.13,len(d))
    ax.scatter(x,d,s=5,facecolor=CN,edgecolor='none',alpha=0.75,zorder=3)
    m,h,p=nb(d)
    ax.errorbar(i,m,yerr=h,fmt='o',ms=3.4,color='#1a1a1a',lw=0.8,capsize=2.0,zorder=4)
    ax.text(i,0.112,'$P$ = %.2f'%p,ha='center',va='top',fontsize=5.5)
ax.axhline(0,color=CG,lw=0.5,ls=(0,(3,2)),zorder=1)
ax.set_xticks([0,1]); ax.set_xticklabels(['ec50 off','ec50 on'])
ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.075,0.118)
ax.set_ylabel('$\\Delta$AUROC, PCM-RF $-$ null')
panel(ax,'a')
ax.set_title('Retrained public model, receptor split',fontsize=6.0,pad=10)

# b  absolute AUROC, both layers, both conventions
ax=fig.add_subplot(gs[0,1])
groups=[('ec50 off','ec50_OFF'),('ec50 on','ec50_ON')]
w=0.26
for i,(nm,lab) in enumerate(groups):
    b=B[B.label==lab]; a=A[A.label==lab]
    vals=[(a.auroc_molor.mean(),CM,'MolOR (author weights)'),
          (b.auroc_pcmrf.mean(),CN,'PCM-RF (retrained here)'),
          (b.auroc_null.mean(),CG,'marginal null')]
    for j,(v,c,l) in enumerate(vals):
        ax.bar(i+(j-1)*w,v,width=w*0.92,color=c,edgecolor='none',
               label=l if i==0 else None,zorder=3)
        ax.text(i+(j-1)*w,v+0.005,'%.3f'%v,ha='center',va='bottom',fontsize=5.0)
ax.set_xticks([0,1]); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylim(0.5,1.02); ax.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0])
ax.set_ylabel('AUROC, receptor split')
ax.legend(loc='upper right',bbox_to_anchor=(1.03,1.035),handlelength=1.0,
          handletextpad=0.45,labelspacing=0.22,fontsize=5.2)
panel(ax,'b')
ax.set_title('Same pairs, same folds, same null',fontsize=6.0,pad=10)

# c  the label convention moves model and null in opposite directions
ax=fig.add_subplot(gs[0,2])
off=A[A.label=='ec50_OFF']; on=A[A.label=='ec50_ON']
offB=B[B.label=='ec50_OFF']; onB=B[B.label=='ec50_ON']
series=[('MolOR',off.auroc_molor.mean(),on.auroc_molor.mean(),CM,'-'),
        ('PCM-RF',offB.auroc_pcmrf.mean(),onB.auroc_pcmrf.mean(),CN,'-'),
        ('null',off.auroc_null.mean(),on.auroc_null.mean(),CG,'-')]
dy={'MolOR':8.5,'PCM-RF':0.0,'null':-8.5}
MX=0.42
mid={'MolOR':(MX,7.0),'PCM-RF':(MX,5.0),'null':(MX,-8.5)}
for nm,v0,v1,c,ls in series:
    ax.plot([0,1],[v0,v1],color=c,lw=1.1,ls=ls,marker='o',ms=3.2,zorder=3)
    ax.annotate(nm,(1,v1),xytext=(5,dy[nm]),textcoords='offset points',
                va='center',ha='left',fontsize=5.5,color=c,
                arrowprops=dict(arrowstyle='-',lw=0.35,color=c,
                                shrinkA=0.5,shrinkB=1.5) if dy[nm] else None)
    mx,my=mid[nm]
    txt=('%+.3f'%(v1-v0)).replace('-','\u2212')
    ax.annotate(txt,(mx,v0+(v1-v0)*mx),xytext=(0,my),
                textcoords='offset points',ha='center',fontsize=5.0,color=c)
ax.set_xticks([0,1]); ax.set_xticklabels(['ec50 off','ec50 on'])
ax.set_xlim(-0.12,1.34); ax.set_ylim(0.775,0.945)
ax.set_ylabel('AUROC, receptor split')
panel(ax,'c')
ax.set_title('Effect of the label convention',fontsize=6.0,pad=10)

save(fig,'natfig_layer2')
print('saved')
