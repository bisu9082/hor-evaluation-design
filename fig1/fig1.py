"""Figure 1 - the evaluation design, the cohort it runs on, and what the null is."""
import numpy as np, json
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
MM=1/25.4; W=183.0; H=104.0
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic',
 'mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.5,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.0,'ytick.major.size':2.0,
 'xtick.labelsize':6,'ytick.labelsize':6,'axes.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':600})
AUTH='#28658A'; RT='#444444'; REF='#A5A5A5'; INK='#111111'; MUT='#5A5A5A'; FIXBG='#EDF1F4'; VARBG='#F6F0E8'
VARED='#9C6B2F'
D=json.load(open('fig1_data.json'))
def rect(x,y,w,h): return [x/W,y/H,w/W,h/H]
fig=plt.figure(figsize=(W*MM,H*MM))

# ---------- a : what is held fixed, what is varied ----------
ax=fig.add_axes(rect(0,56,W,46)); ax.set_xlim(0,W); ax.set_ylim(0,46); ax.axis('off')
FIX=[('cohort','27,231 receptor–odorant pairs, 699 receptors, 216 odorants'),
     ('splits','StratifiedGroupKFold by receptor, 5 folds $\\times$ 5 seeds'),
     ('baseline','one marginal null, the same scores in every comparison'),
     ('metrics','AUROC and average precision, computed per fold'),
     ('inference','Nadeau–Bengio corrected resampled $t$, variance form of the protocol')]
VAR=[('weight provenance','published weights  vs  refitted on our folds'),
     ('label definition','ec50 off  vs  ec50 on'),
     ('representation','pocket 65  vs  residue 398  vs  descriptors 175')]
ax.add_patch(FancyBboxPatch((6,4),100,34,boxstyle='round,pad=0,rounding_size=1.2',
             fc=FIXBG,ec=AUTH,lw=0.6,zorder=1))
ax.text(9,34.8,'held fixed',fontsize=7,fontweight='bold',color=AUTH,va='center',zorder=3)
ax.text(103,34.8,'identical in every cell of the study',fontsize=5.6,color=MUT,va='center',ha='right',zorder=3)
for i,(k,v) in enumerate(FIX):
    yy=28.5-5.0*i
    ax.text(9,yy,k,fontsize=6,fontweight='bold',color=INK,va='center',zorder=3)
    ax.text(31,yy,v,fontsize=6,color=INK,va='center',zorder=3)
ax.add_patch(FancyBboxPatch((114,4),63,34,boxstyle='round,pad=0,rounding_size=1.2',
             fc=VARBG,ec=VARED,lw=0.6,zorder=1))
ax.text(117,34.8,'varied',fontsize=7,fontweight='bold',color=VARED,va='center',zorder=3)
ax.text(174,34.8,'one factor at a time',fontsize=5.6,color=MUT,va='center',ha='right',zorder=3)
for i,(k,v) in enumerate(VAR):
    yy=27.5-9.0*i
    ax.text(117,yy,k,fontsize=6,fontweight='bold',color=INK,va='center',zorder=3)
    ax.text(117,yy-3.8,v,fontsize=5.8,color=INK,va='center',zorder=3)
ax.text(110,21,'+',fontsize=11,color=MUT,ha='center',va='center',zorder=3)

# ---------- b : cohort anatomy ----------
axB=fig.add_axes(rect(20,14,62,32))
for key,c,ls,nm in [('rec_degree',AUTH,'-','receptors'),('cmp_degree',RT,(0,(2.5,1.5)),'odorants')]:
    v=np.sort(np.array(D[key]))
    axB.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=c,lw=1.0,ls=ls,zorder=3)
    axB.plot([np.median(v)],[0.5],marker='o',ms=4.0,mfc='white',mec=c,mew=1.1,zorder=6)
axB.axhline(0.5,color=REF,lw=0.4,ls=(0,(1.5,1.5)),zorder=1)
axB.set_xscale('log'); axB.set_xlim(1,700); axB.set_ylim(0,1.03)
axB.set_xlabel('pairs the entity appears in',labelpad=1.5)
axB.set_ylabel('cumulative fraction of entities',labelpad=2)
h=[plt.Line2D([],[],color=AUTH,lw=1.0),plt.Line2D([],[],color=RT,lw=1.0,ls=(0,(2.5,1.5)))]
axB.legend(h,['receptors, median %d'%D['rec_deg_median'],'odorants, median %d'%D['cmp_deg_median']],
           fontsize=5.6,frameon=False,loc='upper left',handlelength=1.4,labelspacing=0.3,
           borderpad=0.1,handletextpad=0.5)

# ---------- c : what the null separates ----------
axC=fig.add_axes(rect(112,14,64,32))
for lab,ls in [('y_off','-'),('y_on',(0,(2.5,1.5)))]:
    for kind,c in [('pos',AUTH),('neg',REF)]:
        v=np.sort(np.array(D['null_%s_%s'%(kind,lab)]))
        axC.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=c,lw=1.0,ls=ls,zorder=3)
axC.set_xlim(0,0.65); axC.set_ylim(0,1.03)
axC.set_xlabel('null score, scaled to its maximum',labelpad=1.5)
axC.set_ylabel('cumulative fraction',labelpad=2)
h=[plt.Line2D([],[],color=AUTH,lw=1.0),plt.Line2D([],[],color=REF,lw=1.0),
   plt.Line2D([],[],color=INK,lw=1.0),plt.Line2D([],[],color=INK,lw=1.0,ls=(0,(2.5,1.5)))]
axC.legend(h,['measured positive','measured negative','ec50 off','ec50 on'],fontsize=5.4,
           frameon=False,loc='lower right',handlelength=1.4,labelspacing=0.28,
           borderpad=0.1,handletextpad=0.5)
for x,yv,t in [(2,102,'a'),(2,50,'b'),(94,50,'c')]:
    fig.text(x/W,yv/H,t,fontsize=8,fontweight='bold',va='top',ha='left')
fig.savefig('fig1.pdf'); fig.savefig('fig1.png',dpi=300)
print('saved')
