"""Figure 3 - the weight-provenance gap. MolOR published weights minus the same
architecture refitted on our folds, with folds and null held fixed."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl, matplotlib.pyplot as plt
S=_R+'/pcmrf_stat/'
MM=1/25.4; W=183.0; H=96.0
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic',
 'mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.5,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.0,'ytick.major.size':2.0,
 'xtick.labelsize':6,'ytick.labelsize':7,'axes.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':600})
C_AUTH='#28658A'; C_RT='#444444'; C_NULL='#A5A5A5'; INK='#111111'; MUT='#5A5A5A'
RHO=0.25          # n_test/n_train at K=5, the ratio the protocol writes
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO); h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),x.mean()-h,x.mean()+h,2*stats.t.sf(abs(x.mean()/se),n-1),int((x>0).sum()),n
def holm(ps):
    ps=np.asarray(ps,float); k=len(ps); o=np.argsort(ps); a=np.empty(k); r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a
def mn(v,f='%+.3f'): return (f%v).replace('-','\u2212')
def pf(p): return ('%.3f'%p) if p>=0.001 else '<0.001'
def rect(x0,y0,w,h): return [x0/W,y0/H,w/W,h/H]

RT=pd.read_csv(S+'molor_retrain_by_receptor.csv'); L1=pd.read_csv(S+'x3_molor_subset.csv')
k=['label','seed','fold']
D=L1[k+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
   RT[k+['auroc_molor_rt','ap_molor_rt']],on=k)
assert len(D)==50 and len(D.drop_duplicates(k))==50

ROWS=[('ec50_OFF','AUROC','auroc_molor','auroc_molor_rt'),
      ('ec50_OFF','AP','ap_molor','ap_molor_rt'),
      ('ec50_ON','AUROC','auroc_molor','auroc_molor_rt'),
      ('ec50_ON','AP','ap_molor','ap_molor_rt')]
rec={}
for lab,met,cp,cr in ROWS:
    s=D[D.label==lab]; d=s[cp].values-s[cr].values
    m,lo,hi,p,pos,n=nb(d); rec[(lab,met)]=dict(d=d,m=m,lo=lo,hi=hi,p=p,pos=pos,n=n,
        seed=s.assign(_d=d).groupby('seed')._d.mean().values)
qs=holm([rec[(l,m)]['p'] for l,m,_,_ in ROWS])
for (l,m,_,_),q in zip(ROWS,qs): rec[(l,m)]['q']=q
chk={('ec50_OFF','AUROC'):(0.135,25),('ec50_OFF','AP'):(0.204,25),
     ('ec50_ON','AUROC'):(0.066,21),('ec50_ON','AP'):(0.108,24)}
for kk,(mv,pv) in chk.items():
    assert abs(rec[kk]['m']-mv)<6e-4 and rec[kk]['pos']==pv,(kk,rec[kk]['m'],rec[kk]['pos'])
assert rec[('ec50_OFF','AUROC')]['q']<0.001 and abs(rec[('ec50_ON','AUROC')]['q']-0.0414)<6e-4
print('layer-gap values reproduce stats_v25.json')

fig=plt.figure(figsize=(W*MM,H*MM))
# ---------- panel a : layer gap forest ----------
axA=fig.add_axes(rect(48,60,58,24))
YY={r[:2]:-i for i,r in enumerate(ROWS)}
ymin,ymax=-3.55,0.75
for (lab,met),y in YY.items():
    r=rec[(lab,met)]; col=C_AUTH if met=='AUROC' else C_RT; mk='o' if met=='AUROC' else 's'
    axA.plot([r['lo'],r['hi']],[y,y],color=col,lw=0.8,zorder=3)
    for e in (r['lo'],r['hi']): axA.plot([e,e],[y-0.11,y+0.11],color=col,lw=0.8,zorder=3)
    axA.plot([r['m']],[y],marker=mk,ms=4,mfc=col,mec=col,mew=0,ls='none',zorder=5)
    axA.plot(r['seed'],np.full(5,y-0.30),marker='D',ms=2.4,ls='none',mfc='none',mec=col,mew=0.5,zorder=4)
    for xo,t in [(1.20,mn(r['m'])),(1.44,pf(r['p'])),(1.68,pf(r['q'])),(1.92,'%d/%d'%(r['pos'],r['n']))]:
        axA.text(xo,y,t,transform=axA.get_yaxis_transform(),ha='right',va='center',fontsize=6,
                 color=INK,fontweight=('bold' if (xo==1.68 and r['q']<0.05) else 'normal'),clip_on=False)
for xo,t in [(1.20,'\nmean $\\Delta$'),(1.44,'\n$P$'),(1.68,'\nHolm $q$'),(1.92,'folds\n$>$ 0')]:
    axA.text(xo,ymax+0.10,t,transform=axA.get_yaxis_transform(),ha='right',va='bottom',
             fontsize=6,fontweight='bold',linespacing=1.25,multialignment='right')
axA.axvline(0,color=C_NULL,lw=0.5,ls=(0,(3,2)))
axA.set_xlim(-0.05,0.30); axA.set_xticks(np.arange(0.0,0.301,0.10))
axA.set_xticklabels([mn(v,'%+.2f') if v>1e-9 else '0' for v in np.arange(0.0,0.301,0.10)])
axA.set_ylim(ymin,ymax)
axA.set_yticks(list(YY.values()))
axA.set_yticklabels(['%s, %s'%(l.replace('ec50_','ec50 ').lower(),m) for l,m in YY])
axA.set_xlabel('published weights $-$ same architecture refit on our folds',labelpad=2)
axA.tick_params(axis='y',length=0,pad=2); axA.spines['left'].set_visible(False)

# ---------- panel b : per-fold paired scatter ----------
for j,lab in enumerate(['ec50_OFF','ec50_ON']):
    s=D[D.label==lab]; ax=fig.add_axes(rect(26+j*34,14,26,26))
    x,y=s.auroc_molor_rt.values,s.auroc_molor.values
    lo=min(x.min(),y.min()); hi=max(x.max(),y.max()); pad=(hi-lo)*0.09; lo-=pad; hi+=pad
    ax.plot([lo,hi],[lo,hi],color=C_NULL,lw=0.5,ls=(0,(3,2)),zorder=1)
    ax.plot(x,y,marker='o',ms=2.8,ls='none',mfc=C_AUTH,mec=C_AUTH,mew=0,alpha=0.85,zorder=3)
    ax.text(0.05,0.95,'%d/25'%int((y>x).sum()),transform=ax.transAxes,ha='left',va='top',
            fontsize=6,fontweight='bold',color=INK)
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal',adjustable='box')
    t=np.round(np.linspace(lo+pad*1.3,hi-pad*1.3,3),2)
    ax.set_xticks(t); ax.set_yticks(t if j==0 else []); ax.tick_params(labelsize=5.4,pad=1.2)
    ax.set_title(lab.replace('ec50_','ec50 ').lower(),fontsize=6.5,fontweight='bold',pad=2.5)
    ax.set_xlabel('refit AUROC',fontsize=6,labelpad=1.5)
    if j==0: ax.set_ylabel('published-weight AUROC',fontsize=6,labelpad=1.5)

# ---------- panel c : fold-level slopegraph null -> refit -> published ----------
for j,lab in enumerate(['ec50_OFF','ec50_ON']):
    s=D[D.label==lab]; ax=fig.add_axes(rect(106+j*38,14,34,26))
    M=np.c_[s.auroc_null.values,s.auroc_molor_rt.values,s.auroc_molor.values]
    for row in M: ax.plot([0,1,2],row,color=MUT,lw=0.35,alpha=0.40,zorder=2)
    for i,c in enumerate([C_NULL,C_RT,C_AUTH]):
        ax.plot([i],[M[:,i].mean()],marker='_',ms=8,mew=1.6,color=c,zorder=5)
        ax.annotate('%.3f'%M[:,i].mean(),(i,M[:,i].mean()),textcoords='offset points',
                    xytext=(0,5.0),ha='center',va='bottom',fontsize=5.4,color=c,
                    fontweight='bold',zorder=6,
                    bbox=dict(boxstyle='square,pad=0.12',fc='white',ec='none'))
    ax.set_xlim(-0.45,2.45); ax.set_xticks([0,1,2])
    ax.set_xticklabels(['null','refit','published'],fontsize=5.8)
    ax.tick_params(axis='y',labelsize=5.4,pad=1.2); ax.tick_params(axis='x',pad=2)
    ax.set_title(lab.replace('ec50_','ec50 ').lower(),fontsize=6.5,fontweight='bold',pad=2.5)
    if j==0: ax.set_ylabel('AUROC, one line per fold',fontsize=6,labelpad=1.5)
for x,yv,t in [(4,92,'a'),(4,46,'b'),(96,46,'c')]:
    fig.text(x/W,yv/H,t,fontsize=8,fontweight='bold',va='top',ha='left')
fig.savefig(_R+'/fig3/fig3.pdf'); fig.savefig(_R+'/fig3/fig3.png',dpi=300)
print('saved')
