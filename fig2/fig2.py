"""Figure 2 - model against the identical null, six cells.
Every number recomputed from the source CSVs; none transcribed.
Panels a (AUROC) and b (AP) together form each arm's Holm family of four cells."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
S=_R+'/pcmrf_stat/'

MM=1/25.4; W=183.0; H=140.0
mpl.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
    'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans',
    'mathtext.it':'Liberation Sans:italic','mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
    'pdf.fonttype':42,'ps.fonttype':42,
    'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
    'xtick.major.size':2.0,'ytick.major.size':2.0,
    'xtick.labelsize':6,'ytick.labelsize':7,'axes.labelsize':7,
    'axes.spines.top':False,'axes.spines.right':False,
    'figure.dpi':300,'savefig.dpi':600})
C_AUTH='#28658A'; C_RT='#444444'; C_PCM='#8A8A8A'; C_REF='#A5A5A5'
INK='#111111'; MUT='#5A5A5A'; EQC='#2F7D4F'
RHO=0.25          # n_test/n_train at K=5, the ratio the protocol writes
def nb(x):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO); h=stats.t.ppf(0.975,n-1)*se
    return x.mean(),x.mean()-h,x.mean()+h,2*stats.t.sf(abs(x.mean()/se),n-1),int((x>0).sum()),n
def holm(ps):
    ps=np.asarray(ps,float); k=len(ps); o=np.argsort(ps); a=np.empty(k); r=0.0
    for i,ix in enumerate(o): r=max(r,(k-i)*ps[ix]); a[ix]=min(1.0,r)
    return a
def tost(x,marg=0.05):
    x=np.asarray(x,float); n=len(x)
    se=x.std(ddof=1)*np.sqrt(1/n+RHO); m=x.mean()
    return max(stats.t.sf((m+marg)/se,n-1), stats.t.cdf((m-marg)/se,n-1))
def mn(v,f='%+.3f'): return (f%v).replace('-','\u2212')
def pf(p): return ('%.3f'%p) if p>=0.001 else '<0.001'
def rect(x0,y0,w,h): return [x0/W,y0/H,w/W,h/H]

RT=pd.read_csv(S+'molor_retrain_by_receptor.csv')
PC=pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv')
L1=pd.read_csv(S+'x3_molor_subset.csv'); key=['label','seed','fold']
D=L1[key+['auroc_molor','ap_molor','auroc_null','ap_null']].merge(
   RT[key+['auroc_molor_rt','ap_molor_rt','auroc_null','ap_null']],on=key,suffixes=('_L1','_L2')).merge(
   PC[key+['auroc_pcmrf','ap_pcmrf']],on=key)
assert len(D)==50
assert np.allclose(D.auroc_null_L1,D.auroc_null_L2,atol=1e-12)
assert np.allclose(D.ap_null_L1,D.ap_null_L2,atol=1e-12)

MODELS=[('MolOR, published weights','auroc_molor','ap_molor',C_AUTH,'o','L1'),
        ('MolOR, refit here','auroc_molor_rt','ap_molor_rt',C_RT,'s','L2'),
        ('PCM-RF, refit here','auroc_pcmrf','ap_pcmrf',C_PCM,'^','L2')]
GROUPS=[('ec50_OFF','ec50 off'),('ec50_ON','ec50 on')]

# ---- statistics ----------------------------------------------------------
rec={}
for lab,g in GROUPS:
    s=D[D.label==lab]
    for nm,ca,cp,col,mk,layer in MODELS:
        for met,c,nul in [('AUROC',ca,'auroc_null_L1'),('AP',cp,'ap_null_L1')]:
            d=s[c].values-s[nul].values
            m,lo,hi,p,pos,n=nb(d)
            rec[(lab,nm,met)]=dict(d=d,m=m,lo=lo,hi=hi,p=p,pos=pos,n=n,col=col,mk=mk,layer=layer,
                                   seed=s.assign(_d=d).groupby('seed')._d.mean().values)
# Holm: per arm, layer-two family of four cells = {AUROC,AP} x {OFF,ON}
for arm in ['MolOR, refit here','PCM-RF, refit here']:
    ks=[(lab,arm,met) for lab,_ in GROUPS for met in ('AUROC','AP')]
    qs=holm(np.array([rec[k]['p'] for k in ks]))
    for k,q in zip(ks,qs): rec[k]['q']=q
# published arm carries no layer-two family
for lab,_ in GROUPS:
    for met in ('AUROC','AP'): rec[(lab,'MolOR, published weights',met)]['q']=None

# guard: reproduce the Holm values recorded in claims v1.5
chk={('ec50_OFF','PCM-RF, refit here','AUROC'):1.000,('ec50_OFF','PCM-RF, refit here','AP'):0.736,
     ('ec50_ON','PCM-RF, refit here','AUROC'):1.000,('ec50_ON','PCM-RF, refit here','AP'):1.000,
     ('ec50_OFF','MolOR, refit here','AUROC'):1.000,('ec50_OFF','MolOR, refit here','AP'):1.000,
     ('ec50_ON','MolOR, refit here','AUROC'):0.112,('ec50_ON','MolOR, refit here','AP'):0.033}
for k,v in chk.items():
    assert abs(rec[k]['q']-v)<6e-4, (k,rec[k]['q'],v)
print('Holm family reproduces stats_v25.json')

fig=plt.figure(figsize=(W*MM,H*MM))
ROWY={}; y=0
for lab,g in GROUPS:
    for m in MODELS: ROWY[(lab,m[0])]=y; y-=1
    y-=1.0
ymin=y+0.45; ymax=0.95

def forest(ax,met,xlim,xticks,xlabel,cols,band=False):
    for lab,g in GROUPS:
        s=D[D.label==lab]
        for nm,ca,cp,col,mk,layer in MODELS:
            r=rec[(lab,nm,met)]; yy=ROWY[(lab,nm)]
            ax.plot([r['lo'],r['hi']],[yy,yy],color=col,lw=0.8,solid_capstyle='butt',zorder=3)
            for e in (r['lo'],r['hi']): ax.plot([e,e],[yy-0.12,yy+0.12],color=col,lw=0.8,zorder=3)
            ax.plot([r['m']],[yy],marker=mk,ms=4,mfc=col,mec=col,mew=0,ls='none',zorder=5)
            ax.plot(r['seed'],np.full(len(r['seed']),yy-0.34),marker='D',ms=2.4,ls='none',
                    mfc='none',mec=col,mew=0.5,zorder=4)
            for xo,kind in cols:
                if kind=='m':   t,bold=mn(r['m']),False
                elif kind=='p': t,bold=pf(r['p']),False
                elif kind=='q': t,bold=('\u2014' if r['q'] is None else pf(r['q'])),False
                elif kind=='t':
                    pe=tost(r['d'],0.02); t,bold=pf(pe),(pe<0.05)
                elif kind=='t5':
                    pe=tost(r['d'],0.05); t,bold=pf(pe),(pe<0.05)
                elif kind=='f': t,bold='%d/%d'%(r['pos'],r['n']),False
                ax.text(xo,yy,t,transform=ax.get_yaxis_transform(),ha='right',va='center',
                        fontsize=6,color=INK,fontweight=('bold' if bold else 'normal'),clip_on=False)
        top=max(ROWY[(lab,m[0])] for m in MODELS)
        ax.text(0.0,top+0.68,g,transform=ax.get_yaxis_transform(),ha='left',va='center',
                fontsize=6.5,fontweight='bold',color=INK)
        nulv=s[('auroc_null_L1' if met=='AUROC' else 'ap_null_L1')].mean()
        ax.text(0.98,top+0.68,'null %s %.4f'%(met,nulv),transform=ax.get_yaxis_transform(),
                ha='right',va='center',fontsize=6,color=MUT)
    if band:
        ax.axvspan(-0.05,0.05,color=EQC,alpha=0.05,lw=0,zorder=0)
        ax.axvspan(-0.02,0.02,color=EQC,alpha=0.13,lw=0,zorder=0)
        for e in (-0.05,0.05): ax.plot([e,e],[ymin,ymax],color=EQC,lw=0.4,ls=(0,(1.5,1.5)),alpha=0.5,zorder=1)
        for e in (-0.02,0.02): ax.plot([e,e],[ymin,ymax],color=EQC,lw=0.5,ls=(0,(2.5,1.5)),alpha=0.8,zorder=1)
        ax.text(0.0,ymin+0.12,'equivalence margins $\\delta=0.02$ (primary) and $0.05$',
                ha='center',va='bottom',fontsize=5.2,color=EQC,zorder=6,
                bbox=dict(boxstyle='square,pad=0.15',fc='white',ec='none'))
    ax.axvline(0,color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
    ax.set_xlim(*xlim); ax.set_ylim(ymin,ymax)
    ax.set_yticks([ROWY[k] for k in ROWY]); ax.set_yticklabels([k[1] for k in ROWY])
    ax.set_xticks(xticks)
    ax.set_xticklabels([mn(v,'%+.2f') if abs(v)>1e-9 else '0' for v in xticks])
    ax.set_xlabel(xlabel,labelpad=2)
    ax.tick_params(axis='y',length=0,pad=2)
    ax.spines['left'].set_visible(False)

# ---------------- panel a : AUROC ----------------
axA=fig.add_axes(rect(46,94,56,34))
COLA=[(1.17,'m'),(1.37,'p'),(1.55,'q'),(1.78,'t'),(1.98,'t5')]
forest(axA,'AUROC',(-0.20,0.20),np.arange(-0.20,0.201,0.10),
       '$\\Delta$AUROC against the identical null',COLA,band=True)
for xo,ttl in [(1.17,'\nmean $\\Delta$'),(1.37,'\n$P$'),(1.55,'\nHolm $q$'),
               (1.78,'TOST\n$\\delta$=0.02'),(1.98,'TOST\n$\\delta$=0.05')]:
    axA.text(xo,ymax+0.10,ttl,transform=axA.get_yaxis_transform(),ha='right',va='bottom',
             fontsize=6,fontweight='bold',linespacing=1.25,multialignment='right')

# ---------------- panel b : AP ----------------
axB=fig.add_axes(rect(46,46,56,34))
COLB=[(1.20,'m'),(1.44,'p'),(1.68,'q'),(1.97,'f')]
forest(axB,'AP',(-0.30,0.30),np.arange(-0.30,0.301,0.15),
       '$\\Delta$average precision against the identical null',COLB)
for xo,ttl in [(1.20,'\nmean $\\Delta$'),(1.44,'\n$P$'),(1.68,'\nHolm $q$'),(1.97,'folds\n$>$ null')]:
    axB.text(xo,ymax+0.10,ttl,transform=axB.get_yaxis_transform(),ha='right',va='bottom',
             fontsize=6,fontweight='bold',linespacing=1.25,multialignment='right')

axB.text(1.97,ymin-0.26,'no equivalence margin for average precision was\nfixed in the protocol, so no TOST is reported here',
         transform=axB.get_yaxis_transform(),ha='right',va='top',fontsize=5.2,color=MUT,
         linespacing=1.3,multialignment='right',clip_on=False)

# ---------------- panel c : per-fold paired scatter, shared range within label ----
BX={'ec50_OFF':42.0,'ec50_ON':118.0}; sq=17.0; gp=5.0
for lab,g in GROUPS:
    s_=D[D.label==lab]
    xs=s_.auroc_null_L1.values
    allv=np.concatenate([xs]+[s_[m[1]].values for m in MODELS])
    lo,hi=allv.min(),allv.max(); pad=(hi-lo)*0.09; lo-=pad; hi+=pad
    for j,(nm,ca,cp,col,mk,layer) in enumerate(MODELS):
        ax=fig.add_axes(rect(BX[lab]+j*(sq+gp),10,sq,sq))
        ys=s_[ca].values
        ax.plot([lo,hi],[lo,hi],color=C_REF,lw=0.5,ls=(0,(3,2)),zorder=1)
        ax.plot(xs,ys,marker=mk,ms=2.6,ls='none',mfc=col,mec=col,mew=0,alpha=0.85,zorder=3)
        ax.text(0.05,0.95,'%d/25'%int((ys>xs).sum()),transform=ax.transAxes,
                ha='left',va='top',fontsize=6,fontweight='bold',color=INK)
        ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal',adjustable='box')
        tk=np.round(np.linspace(lo+pad*1.3,hi-pad*1.3,3),2)
        ax.set_xticks(tk); ax.set_yticks(tk if j==0 else [])
        ax.tick_params(labelsize=5,pad=1.2)
        ax.set_title(nm.replace(', ',',\n'),fontsize=5.8,pad=2.0,color=INK)
        if j==0:
            ax.set_ylabel('model AUROC',fontsize=6,labelpad=1.5)
            ax.text(0.0,1.46,g,transform=ax.transAxes,ha='left',va='bottom',
                    fontsize=6.5,fontweight='bold',color=INK)
        if j==1:
            ax.set_xlabel('null AUROC (identical within label)',fontsize=6,labelpad=1.5)

for x,yv,t in [(4,133,'a'),(4,85,'b'),(4,35,'c')]:
    fig.text(x/W,yv/H,t,fontsize=8,fontweight='bold',va='top',ha='left')
fig.savefig(_R+'/fig2/fig2.pdf'); fig.savefig(_R+'/fig2/fig2.png',dpi=300)
print('saved')
