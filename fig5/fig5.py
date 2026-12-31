"""Figure 5 - what the inference depends on.

Panel c, the fold generator, moved to Supplementary Figure 2: it is a property of the protocol
rather than of the inference, and the two panels that remain read better given the room.
"""
import numpy as np, json
import matplotlib as mpl, matplotlib.pyplot as plt
MM=1/25.4; W=183.0; H=62.0
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic',
 'mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.5,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.0,'ytick.major.size':2.0,
 'xtick.labelsize':6,'ytick.labelsize':6,'axes.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':600})
AUTH='#28658A'; RT='#444444'; PCM='#8A8A8A'; REF='#A5A5A5'; INK='#111111'; MUT='#5A5A5A'; EQC='#2F7D4F'
COL={'PCM-RF, refit':PCM,'MolOR, refit':RT,'MolOR, published':AUTH}
MK ={'PCM-RF, refit':'^','MolOR, refit':'s','MolOR, published':'o'}
D=json.load(open('fig5_data.json'))
def rect(x,y,w,h): return [x/W,y/H,w/W,h/H]
def mn(v,f='%+.3f'): return (f%v).replace('-','\u2212')
fig=plt.figure(figsize=(W*MM,H*MM))

# ---------- a : rho sensitivity ----------
axA=fig.add_axes(rect(18,13,54,38))
rho=np.array(D['rho_grid'])
for key,v in D['cells'].items():
    nm,lab=key.split(' | ')
    axA.plot(rho,v,color=COL[nm],lw=0.9,ls=('-' if lab=='ec50_OFF' else (0,(2.5,1.5))),zorder=3)
axA.axhline(0.05,color=EQC,lw=0.6,ls=(0,(1.5,1.5)))
axA.text(0.012,0.062,'$\\alpha=0.05$',fontsize=5.6,color=EQC,ha='left',va='bottom')
axA.axvline(0.20,color=REF,lw=0.5,ls=(0,(3,2)))
axA.text(0.20,1.02,'protocol form\n($n_{\\mathrm{test}}/n_{\\mathrm{train}}$)',fontsize=5.6,color=MUT,
         ha='center',va='bottom',linespacing=1.2)
axA.plot([0.225],[0.05],marker='o',ms=5.0,mfc='none',mec=RT,mew=1.1,zorder=6,clip_on=False)
axA.annotate('MolOR refit, ec50 on,\ncrosses $\\alpha$ at $\\rho=0.225$',(0.225,0.05),
             xytext=(0.745,0.035),textcoords='data',fontsize=5.4,color=RT,
             ha='right',va='bottom',linespacing=1.2,
             arrowprops=dict(arrowstyle='-',color=RT,lw=0.5,shrinkA=1,shrinkB=4))
axA.set_xlim(0,0.76); axA.set_ylim(0,1.05)
axA.set_xlabel('assumed train–test correlation $\\rho$',labelpad=2)
axA.set_ylabel('$P$ against the null',labelpad=2)
blank=plt.Line2D([],[],color='none')
hh=[blank]+[plt.Line2D([],[],color=COL[n],lw=1.0) for n in COL]+[blank,blank,
    plt.Line2D([],[],color=INK,lw=1.0),plt.Line2D([],[],color=INK,lw=1.0,ls=(0,(2.5,1.5)))]
ll=['$\\bf{model}$']+list(COL)+['','$\\bf{label}$','ec50 off','ec50 on']
lg=axA.legend(hh,ll,fontsize=5.4,frameon=False,loc='upper left',bbox_to_anchor=(1.03,1.02),
              handlelength=1.4,labelspacing=0.22,borderpad=0.1,handletextpad=0.5)
lg._legend_box.align='left'

# ---------- b : per-seed consistency ----------
axB=fig.add_axes(rect(112,13,52,38))
keys=[k for k in D['seeds'] if 'published' not in k]
keys=sorted(keys,key=lambda k:(k.split(' | ')[1],k))
ys={k:-i for i,k in enumerate(keys)}
for k,y in ys.items():
    nm,lab=k.split(' | '); v=np.array(D['seeds'][k]); c=COL[nm]
    axB.plot(v,np.full(len(v),y),marker=MK[nm],ms=3.4,ls='none',mfc=c,mec=c,mew=0,alpha=0.9,zorder=3)
    axB.plot([v.mean()],[y],marker='|',ms=9,mew=1.4,color=c,zorder=5)
    axB.text(1.06,y,'%d/5'%int((v>0).sum()),transform=axB.get_yaxis_transform(),
             ha='left',va='center',fontsize=6,color=INK,clip_on=False)
axB.axvline(0,color=REF,lw=0.5,ls=(0,(3,2)))
axB.text(1.06,0.75,'seeds\n$>0$',transform=axB.get_yaxis_transform(),ha='left',va='bottom',
         fontsize=5.8,fontweight='bold',linespacing=1.25)
axB.set_xlim(-0.108,0.045); axB.set_ylim(-3.6,0.7)
axB.set_xticks([-0.09,-0.06,-0.03,0,0.03])
axB.set_xticklabels([mn(v,'%+.2f') if abs(v)>1e-9 else '0' for v in [-0.09,-0.06,-0.03,0,0.03]])
axB.set_yticks(list(ys.values()))
axB.set_yticklabels(['%s, %s'%(k.split(' | ')[0].replace(', refit',''),
                     k.split(' | ')[1].replace('ec50_','ec50 ').lower()) for k in ys])
axB.set_xlabel('per-seed mean $\\Delta$AUROC',labelpad=2)
axB.tick_params(axis='y',length=0,pad=2); axB.spines['left'].set_visible(False)

for x,yv,t_ in [(2,58,'a'),(94,58,'b')]:
    fig.text(x/W,yv/H,t_,fontsize=8,fontweight='bold',va='top',ha='left')
fig.savefig('fig5.pdf'); fig.savefig('fig5.png',dpi=300)
print('saved')
