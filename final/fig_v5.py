"""C-2 benchmark figure. Layout from the design proposal; every number is
recomputed from the source CSVs, none transcribed."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, json
from scipy import stats
S=_R+'/pcmrf_stat/'
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MM=1/25.4; W=183.0; H=116.0
mpl.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'pdf.fonttype':42,'ps.fonttype':42,
    'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
    'xtick.major.size':2.0,'ytick.major.size':2.0,
    'xtick.labelsize':6,'ytick.labelsize':7,'axes.labelsize':7,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'figure.dpi':300,'savefig.dpi':600})
C_AUTH='#28658A'; C_RT='#444444'; C_PCM='#8A8A8A'; C_REF='#A5A5A5'; INK='#111111'; MUT='#5A5A5A'
RHO=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO)); h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),x.mean()-h,x.mean()+h,2*stats.t.sf(abs(x.mean()/se),n-1),int((x>0).sum()),n
def holm(ps):
    ps=np.asarray(ps,float); k=len(ps); o=np.argsort(ps); a=np.empty(k); r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a
def tost(x,marg=0.05):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO)); m=x.mean()
    return max(stats.t.sf((m+marg)/se,n-1), stats.t.cdf((m-marg)/se,n-1))
def mn(v,f='%+.3f'): return (f%v).replace('-','\u2212')
def rect(x0,y0,w,h): return [x0/W,y0/H,w/W,h/H]

RT=pd.read_csv(S+'molor_retrain_by_receptor.csv'); PC=pd.read_csv(_R+'/final/pcmrf_v2_by_receptor.csv')
L1=pd.read_csv(S+'x3_molor_subset.csv'); key=['label','seed','fold']
D=L1[key+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
   RT[key+['auroc_molor_rt','ap_molor_rt','auroc_null','ap_null']],on=key,suffixes=('_L1','_L2')).merge(
   PC[key+['auroc_pcmrf','ap_pcmrf']],on=key)
assert len(D)==50 and np.allclose(D.auroc_null_L1,D.auroc_null_L2,atol=1e-12)
ST=json.load(open(_R+'/final/strictness_v2.json'))
STO=json.load(open(S+'strictness.json'))
MODELS=[('MolOR, published weights','auroc_molor',C_AUTH,'o'),
        ('MolOR, retrained here','auroc_molor_rt',C_RT,'s'),
        ('PCM-RF, retrained here','auroc_pcmrf',C_PCM,'^')]
GROUPS=[('ec50_OFF','ec50 off'),('ec50_ON','ec50 on')]

fig=plt.figure(figsize=(W*MM,H*MM))
# ---------------- panel a ----------------
axA=fig.add_axes(rect(34,62,48,40)); axS=fig.add_axes(rect(124,62,38,40))
ROWY={}; y=0
for lab,g in GROUPS:
    for m in MODELS: ROWY[(lab,m[0])]=y; y-=1
    y-=1.0
ymin=y+0.5; ymax=0.95
for lab,g in GROUPS:
    s=D[D.label==lab]; nul=s.auroc_null_L1.values
    for mname,col,c,mk in MODELS:
        yy=ROWY[(lab,mname)]; d=s[col].values-nul
        m,lo,hi,p,pos,n=nb(d)
        axA.plot([lo,hi],[yy,yy],color=c,lw=0.8,solid_capstyle='butt',zorder=3)
        for e in (lo,hi): axA.plot([e,e],[yy-0.12,yy+0.12],color=c,lw=0.8,zorder=3)
        axA.plot([m],[yy],marker=mk,ms=4,mfc=c,mec=c,mew=0,ls='none',zorder=5)
        sm=s.assign(d=d).groupby('seed').d.mean().values
        axA.plot(sm,np.full(len(sm),yy-0.34),marker='D',ms=2.5,ls='none',mfc='none',mec=c,mew=0.5,zorder=4)
        axA.text(1.12,yy,mn(m),transform=axA.get_yaxis_transform(),ha='right',va='center',fontsize=6,color=INK,clip_on=False)
        axA.text(1.42,yy,('%.3f'%p) if p>=0.001 else '<0.001',transform=axA.get_yaxis_transform(),
                 ha='right',va='center',fontsize=6,color=INK,clip_on=False)
        pe=tost(d); eq=(pe<0.05)
        axA.text(1.72,yy,('%.3f'%pe) if pe>=0.001 else '<0.001',transform=axA.get_yaxis_transform(),
                 ha='right',va='center',fontsize=6,color=INK,
                 fontweight=('bold' if eq else 'normal'),clip_on=False)
        for j,v in enumerate(d>0):
            axS.add_patch(Rectangle((j+0.12,yy-0.19),0.76,0.38,facecolor=c if v else 'none',edgecolor=c,lw=0.35,zorder=3))
        axS.text(26.6,yy,'%d/%d'%(pos,n),ha='left',va='center',fontsize=6,color=INK,clip_on=False)
    top=max(ROWY[(lab,m[0])] for m in MODELS)
    axA.text(0.0,top+0.70,'%s'%g,transform=axA.get_yaxis_transform(),ha='left',va='center',
             fontsize=6.5,fontweight='bold',color=INK)
    axA.text(0.80,top+0.70,'null AUROC %.4f'%s.auroc_null_L1.mean(),transform=axA.get_yaxis_transform(),
             ha='left',va='center',fontsize=6,color=MUT)
axA.axvspan(-0.05,0.05,color='#2F7D4F',alpha=0.065,lw=0,zorder=0)
for e in (-0.05,0.05): axA.plot([e,e],[ymin,ymax],color='#2F7D4F',lw=0.4,ls=(0,(1.5,1.5)),alpha=0.55,zorder=1)
axA.axvline(0,color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
axA.set_xlim(-0.20,0.20); axA.set_ylim(ymin,ymax)
axA.set_yticks([ROWY[k] for k in ROWY]); axA.set_yticklabels([k[1] for k in ROWY])
axA.set_xticks(np.arange(-0.20,0.201,0.10))
axA.set_xticklabels([mn(v,'%+.2f') if abs(v)>1e-9 else '0' for v in np.arange(-0.20,0.201,0.10)])
axA.set_xlabel('$\\Delta$AUROC against the identical null',labelpad=2)
axA.tick_params(axis='y',length=0,pad=2)
axA.text(1.10,ymax+0.12,'mean',transform=axA.get_yaxis_transform(),ha='right',va='bottom',fontsize=6,fontweight='bold')
axA.text(1.42,ymax+0.12,'$P$',transform=axA.get_yaxis_transform(),ha='right',va='bottom',fontsize=6,fontweight='bold')
axA.text(1.72,ymax+0.12,'TOST $P$',transform=axA.get_yaxis_transform(),ha='right',va='bottom',fontsize=6,fontweight='bold')
axS.set_xlim(0,31); axS.set_ylim(ymin,ymax); axS.axis('off')
axS.text(0,ymax+0.12,'25 folds   filled, above the null',ha='left',va='bottom',fontsize=6,fontweight='bold')

# ---------------- panel b ----------------
axB=fig.add_axes(rect(28,15,44,28))
rows=[]; ps=[]
for lab,g in GROUPS:
    s=D[D.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_molor_rt'),('AP','ap_molor','ap_molor_rt')]:
        m,lo,hi,p,pos,n=nb(s[a].values-s[b].values)
        rows.append(dict(g=g,met=met,m=m,lo=lo,hi=hi,pos=pos,n=n)); ps.append(p)
B=pd.DataFrame(rows); B['q']=holm(np.array(ps))
yb={}; y=0
for lab,g in GROUPS:
    for met in ['AUROC','AP']: yb[(g,met)]=y; y-=1
    y-=0.9
for _,r in B.iterrows():
    yy=yb[(r.g,r.met)]
    axB.plot([r.lo,r.hi],[yy,yy],color=C_RT,lw=0.8,solid_capstyle='butt',zorder=3)
    for e in (r.lo,r.hi): axB.plot([e,e],[yy-0.12,yy+0.12],color=C_RT,lw=0.8,zorder=3)
    axB.plot([r.m],[yy],marker='o',ms=4,mfc=C_RT,mec=C_RT,mew=0,ls='none',zorder=5)
    axB.text(1.20,yy,('%.3f'%r.q) if r.q>=0.001 else '<0.001',transform=axB.get_yaxis_transform(),
             ha='right',va='center',fontsize=6,clip_on=False)
    axB.text(1.45,yy,'%d/%d'%(r.pos,r.n),transform=axB.get_yaxis_transform(),ha='right',va='center',fontsize=6,clip_on=False)
axB.axvline(0,color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
ybmin=min(yb.values())
axB.set_xlim(-0.10,0.30); axB.set_ylim(ybmin-0.75,0.8)
axB.set_yticks(list(yb.values())); axB.set_yticklabels(['%s, %s'%k for k in yb])
axB.tick_params(axis='y',length=0,pad=2)
axB.set_xticks([-0.1,0,0.1,0.2,0.3]); axB.set_xticklabels(['\u22120.1','0','0.1','0.2','0.3'])
axB.set_xlabel('published weights $-$ weights refitted here',labelpad=2)
axB.text(1.20,0.9,'Holm $q$',transform=axB.get_yaxis_transform(),ha='right',va='bottom',fontsize=6,fontweight='bold')
axB.text(1.45,0.9,'folds',transform=axB.get_yaxis_transform(),ha='right',va='bottom',fontsize=6,fontweight='bold')
axB.text(0.30,ybmin-0.42,'published weights higher $\\rightarrow$',ha='right',va='center',fontsize=5.5,color=MUT)

# ---------------- panel c ----------------
axC=fig.add_axes(rect(134,15,42,28))
ITEMS=[('PCM-RF pocket encoding','pocket',ST,C_PCM,'receptors'),
       ("authors' full residue table",'sequence',ST,'#6E6E6E','receptors'),
       ('MolOR sequence embedding','esm',STO,C_AUTH,'receptors'),
       ('compound descriptor block','descriptor',ST,'#B08A2E','compounds')]
lab2=[]
for i,(nm,k,src,c,ax) in enumerate(ITEMS):
    e=src[k]; v=np.array(e['folds']); yy=-i
    axC.plot([v.min(),v.max()],[yy,yy],color=c,lw=0.7,solid_capstyle='butt',zorder=3)
    for q in (v.min(),v.max()): axC.plot([q,q],[yy-0.10,yy+0.10],color=c,lw=0.7,zorder=3)
    axC.plot([v.mean()],[yy],marker='o',ms=3.6,mfc=c,mec=c,mew=0,ls='none',zorder=5)
    tx=v.max()+0.04
    ha='left'
    if tx>0.86: tx=v.min()-0.04; ha='right'
    axC.text(tx,yy,'%.3f'%v.mean(),ha=ha,va='center',fontsize=6,color=INK)
    lab2.append('%s\n%d of %d %s distinct' % (nm, e['distinct'], e['total'], ax))
axC.axhline(-2.5,color=C_REF,lw=0.4,ls=(0,(2,2)),zorder=1)
axC.text(1.0,-2.5,' ',transform=axC.get_yaxis_transform())

axC.set_xlim(-0.05,1.0); axC.set_ylim(-3.75,0.75)
axC.set_yticks([0,-1,-2,-3]); axC.set_yticklabels(lab2,fontsize=5.6,linespacing=1.25)
axC.tick_params(axis='y',length=0,pad=2)
axC.set_xticks([0,0.25,0.5,0.75,1.0])
axC.set_xlabel('test pairs with an input-identical\ntwin in the training fold',labelpad=2)

# ---------------- letters and headings ----------------
def head(xmm,ymm,letter,title):
    fig.text(xmm/W,ymm/H,letter,fontsize=8,fontweight='bold',va='baseline',ha='left')
    fig.text((xmm+6)/W,ymm/H,title,fontsize=7.5,fontweight='bold',va='baseline',ha='left',color=INK)
head(4,109,'a','Performance relative to the identical null')
head(4,50,'b','Effect of weight provenance, architecture held fixed')
head(104,50,'c','Split strictness depends on the representation')
fig.savefig(_R+'/final/natfig_c2.pdf'); fig.savefig(_R+'/final/natfig_c2.png',dpi=300)
print('saved')
