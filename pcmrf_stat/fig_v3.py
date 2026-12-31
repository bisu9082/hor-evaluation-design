"""Figure: C-2 benchmark. Layout follows the design proposal; every number is
recomputed here from the source CSVs, none is transcribed."""
import numpy as np, pandas as pd, json
from scipy import stats
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MM=1/25.4
mpl.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
    'pdf.fonttype':42,'ps.fonttype':42,
    'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
    'xtick.major.size':2.0,'ytick.major.size':2.0,
    'xtick.labelsize':6,'ytick.labelsize':6,'axes.labelsize':7,
    'axes.spines.top':False,'axes.spines.right':False,
    'figure.dpi':300,'savefig.dpi':600,
})
C_AUTH='#28658A'; C_RT='#444444'; C_PCM='#888888'; C_REF='#9a9a9a'; INK='#111111'
RHO=0.25
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO/(1-RHO))
    h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),x.mean()-h,x.mean()+h,2*stats.t.sf(abs(x.mean()/se),n-1),int((x>0).sum()),n
def holm(ps):
    ps=np.asarray(ps,float); k=len(ps); o=np.argsort(ps); a=np.empty(k); r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a

RT=pd.read_csv('molor_retrain_by_receptor.csv')
PC=pd.read_csv('pcmrf_by_receptor.csv')
L1=pd.read_csv('x3_molor_subset.csv')
key=['label','seed','fold']
D=L1[key+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
   RT[key+['auroc_molor_rt','ap_molor_rt','auroc_null','ap_null']],on=key,suffixes=('_L1','_L2')).merge(
   PC[key+['auroc_pcmrf','ap_pcmrf']],on=key)
assert len(D)==50 and np.allclose(D.auroc_null_L1,D.auroc_null_L2,atol=1e-12)
ST=json.load(open('strictness.json'))

MODELS=[('MolOR, author weights','auroc_molor',C_AUTH,'o'),
        ('MolOR, retrained here','auroc_molor_rt',C_RT,'s'),
        ('PCM-RF, retrained here','auroc_pcmrf',C_PCM,'^')]
GROUPS=[('ec50_OFF','ec50 off'),('ec50_ON','ec50 on')]

fig=plt.figure(figsize=(183*MM,116*MM))
L,R=0.0,1.0
# ---- panel a : 183 x 64 mm, forest + sign strip
ha=64/116
axA=fig.add_axes([0.150,1-ha+0.085,0.455,ha-0.155])
axS=fig.add_axes([0.640,1-ha+0.085,0.135,ha-0.155])
axS.set_navigate(False)

ROWY={}; y=0
for gi,(lab,gname) in enumerate(GROUPS):
    for mi,(mname,col,c,mk) in enumerate(MODELS):
        ROWY[(lab,mname)]=y; y-=1
    y-=0.9
ymin=y+0.6; ymax=1.0

for lab,gname in GROUPS:
    s=D[D.label==lab]; nul=s.auroc_null_L1.values
    for mname,col,c,mk in MODELS:
        yy=ROWY[(lab,mname)]
        d=s[col].values-nul
        m,lo,hi,p,pos,n=nb(d)
        axA.plot([lo,hi],[yy,yy],color=c,lw=0.8,solid_capstyle='butt',zorder=3)
        axA.plot([lo,lo],[yy-0.13,yy+0.13],color=c,lw=0.8,zorder=3)
        axA.plot([hi,hi],[yy-0.13,yy+0.13],color=c,lw=0.8,zorder=3)
        axA.plot([m],[yy],marker=mk,ms=4,mfc=c,mec=c,mew=0,zorder=5,ls='none')
        sm=s.assign(d=d).groupby('seed').d.mean().values
        axA.plot(sm,np.full(len(sm),yy-0.33),marker='D',ms=2.5,ls='none',
                 mfc='none',mec=c,mew=0.5,zorder=4)
        axA.text(0.205,yy,('%+.3f'%m).replace('-','\u2212'),transform=axA.get_yaxis_transform(),
                 ha='left',va='center',fontsize=6,color=INK,clip_on=False)
        axA.text(0.300,yy,('%.3f'%p) if p>=0.001 else '<0.001',
                 transform=axA.get_yaxis_transform(),ha='left',va='center',fontsize=6,color=INK,clip_on=False)
        # sign strip
        sgn=(d>0)
        for j,v in enumerate(sgn):
            axS.add_patch(Rectangle((j+0.12,yy-0.20),0.76,0.40,
                facecolor=c if v else 'none',edgecolor=c,lw=0.35,zorder=3))
        axS.text(26.4,yy,'%d/%d'%(pos,n),ha='left',va='center',fontsize=6,color=INK,clip_on=False)
    gy=[ROWY[(lab,m[0])] for m in MODELS]
    axA.text(-0.205,max(gy)+0.62,'%s   null AUROC %.4f'%(gname,s.auroc_null_L1.mean()),
             ha='left',va='center',fontsize=6.5,fontweight='bold',color=INK)

axA.axvline(0,color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
axA.set_xlim(-0.20,0.20); axA.set_ylim(ymin,ymax)
axA.set_yticks([ROWY[k] for k in ROWY])
axA.set_yticklabels([k[1] for k in ROWY],fontsize=7)
axA.set_xticks(np.arange(-0.20,0.201,0.10))
axA.set_xticklabels([('%+.2f'%v).replace('-','\u2212') if v!=0 else '0' for v in np.arange(-0.20,0.201,0.10)])
axA.set_xlabel('$\\Delta$AUROC against the identical null',fontsize=7,labelpad=2)
axA.tick_params(axis='y',length=0)
axA.text(0.205,1.0,'mean',transform=axA.get_yaxis_transform(),ha='left',va='bottom',fontsize=6,fontweight='bold')
axA.text(0.300,1.0,'$P$',transform=axA.get_yaxis_transform(),ha='left',va='bottom',fontsize=6,fontweight='bold')
axS.set_xlim(0,30); axS.set_ylim(ymin,ymax); axS.axis('off')
axS.text(0,1.0,'25 folds, filled = above null',transform=axS.get_yaxis_transform(),
         ha='left',va='bottom',fontsize=6,fontweight='bold')
fig.text(0.012,0.975,'a',fontsize=8,fontweight='bold',va='top')
fig.text(0.150,0.975,'Performance relative to the identical null',fontsize=7.5,fontweight='bold',va='top')

# ---- panel b : weight provenance, 100 x 46 mm
hb=46/116
axB=fig.add_axes([0.150,0.085,0.300,hb-0.040])
rows=[]; ps=[]
for lab,gname in GROUPS:
    s=D[D.label==lab]
    for met,a,b in [('AUROC','auroc_molor','auroc_molor_rt'),('AP','ap_molor','ap_molor_rt')]:
        m,lo,hi,p,pos,n=nb(s[a].values-s[b].values)
        rows.append(dict(g=gname,met=met,m=m,lo=lo,hi=hi,p=p,pos=pos,n=n)); ps.append(p)
B=pd.DataFrame(rows); B['q']=holm(np.array(ps))
yb={}; y=0
for gi,(lab,gname) in enumerate(GROUPS):
    for met in ['AUROC','AP']:
        yb[(gname,met)]=y; y-=1
    y-=0.8
for _,r in B.iterrows():
    yy=yb[(r.g,r.met)]
    axB.plot([r.lo,r.hi],[yy,yy],color=C_RT,lw=0.8,solid_capstyle='butt',zorder=3)
    for e in (r.lo,r.hi): axB.plot([e,e],[yy-0.13,yy+0.13],color=C_RT,lw=0.8,zorder=3)
    axB.plot([r.m],[yy],marker='o',ms=4,mfc=C_RT,mec=C_RT,mew=0,ls='none',zorder=5)
    axB.text(0.315,yy,('%.3f'%r.q) if r.q>=0.001 else '<0.001',
             transform=axB.get_yaxis_transform(),ha='left',va='center',fontsize=6,clip_on=False)
    axB.text(0.445,yy,'%d/%d'%(r.pos,r.n),transform=axB.get_yaxis_transform(),
             ha='left',va='center',fontsize=6,clip_on=False)
axB.axvline(0,color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
axB.set_xlim(-0.10,0.30); axB.set_ylim(min(yb.values())-0.6,0.9)
axB.set_yticks(list(yb.values())); axB.set_yticklabels(['%s, %s'%(k[0],k[1]) for k in yb],fontsize=7)
axB.tick_params(axis='y',length=0)
axB.set_xticks([-0.1,0,0.1,0.2,0.3])
axB.set_xticklabels([('\u22120.1'),'0','0.1','0.2','0.3'])
axB.set_xlabel('author weights $-$ weights refitted here',fontsize=7,labelpad=2)
axB.text(0.315,0.9,'Holm $q$',transform=axB.get_yaxis_transform(),ha='left',va='bottom',fontsize=6,fontweight='bold')
axB.text(0.445,0.9,'folds',transform=axB.get_yaxis_transform(),ha='left',va='bottom',fontsize=6,fontweight='bold')
axB.annotate('author weights higher $\\rightarrow$',xy=(0.30,min(yb.values())-0.45),
             ha='right',va='center',fontsize=5.5,color='#666666')
fig.text(0.012,0.44,'b',fontsize=8,fontweight='bold',va='top')
fig.text(0.150,0.44,'Effect of weight provenance, architecture held fixed',fontsize=7.5,fontweight='bold',va='top')

# ---- panel c : representation overlap, 78 x 46 mm
axC=fig.add_axes([0.700,0.085,0.270,hb-0.040])
items=[('PCM-RF pocket, 65 features','pcm',C_PCM),('MolOR full sequence','esm',C_AUTH)]
for i,(nm,k,c) in enumerate(items):
    v=np.array(ST[k]['folds']); yy=-i
    axC.plot([v.min(),v.max()],[yy,yy],color=c,lw=0.6,solid_capstyle='butt',zorder=3)
    axC.plot([v.mean()],[yy],marker='o',ms=4,mfc=c,mec=c,mew=0,ls='none',zorder=5)
    axC.text(v.mean(),yy+0.26,'%.3f'%v.mean(),ha='center',va='bottom',fontsize=6,color=INK)
    axC.text(1.02,yy,'%d/%d distinct\ninputs'%(ST[k]['distinct'],ST[k]['total']),
             transform=axC.get_yaxis_transform(),ha='left',va='center',fontsize=5.5,color='#555555',clip_on=False)
axC.set_xlim(0,1); axC.set_ylim(-1.7,0.7)
axC.set_yticks([0,-1]); axC.set_yticklabels([it[0] for it in items],fontsize=7)
axC.tick_params(axis='y',length=0)
axC.set_xticks([0,0.25,0.5,0.75,1.0])
axC.set_xlabel('test pairs with an input-identical\ntraining twin (fraction)',fontsize=7,labelpad=2)
fig.text(0.562,0.44,'c',fontsize=8,fontweight='bold',va='top')
fig.text(0.700,0.44,'Representation-dependent split strictness',fontsize=7.5,fontweight='bold',va='top')

fig.savefig('natfig_c2.pdf'); fig.savefig('natfig_c2.png',dpi=300)
print('saved')
