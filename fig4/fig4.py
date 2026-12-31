"""Figure 4 - the receptor representations the models consume do not separate
receptors, so a split that holds out receptors does not hold out their inputs."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json, collections
import matplotlib as mpl, matplotlib.pyplot as plt
MM=1/25.4; W=183.0; H=110.0
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic',
 'mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.5,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.0,'ytick.major.size':2.0,
 'xtick.labelsize':6,'ytick.labelsize':7,'axes.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':600})
C={'pocket':'#28658A','pocket 60':'#7FB2CE','residue table':'#444444','compound descriptors':'#8A8A8A'}
MK={'pocket':'o','pocket 60':'D','residue table':'s','compound descriptors':'^'}
INK='#111111'; MUT='#5A5A5A'; REF='#A5A5A5'
D=json.load(open(_R+'/fig4/fig4_data.json'))
REPS=['pocket','pocket 60','residue table','compound descriptors']
LBL={'pocket':'pocket, 27 positions','pocket 60':'pocket, 60 positions','residue table':'residue table','compound descriptors':'compound descriptors'}
def rect(x,y,w,h): return [x/W,y/H,w/W,h/H]
rng=np.random.default_rng(7)

fig=plt.figure(figsize=(W*MM,H*MM))
# ---------- a : exact-match twin rate ----------
axA=fig.add_axes(rect(44,60,136,40))
rows=[]; y=0
for r in REPS:
    for lab in ['y_off','y_on']: rows.append((r,lab,y)); y-=1
    y-=0.9
ymin,ymax=y+0.5,0.8
for r,lab,yy in rows:
    v=np.array(D[r]['twin_'+lab]); c=C[r]
    axA.plot(v,yy+rng.uniform(-0.13,0.13,len(v)),marker='o',ms=1.9,ls='none',
             mfc=c,mec=c,mew=0,alpha=0.42,zorder=3)
    axA.plot([v.mean()],[yy],marker=MK[r],ms=4.2,mfc=c,mec=c,mew=0,ls='none',zorder=5)
    axA.text(-0.018,yy,'%.3f'%v.mean(),transform=axA.get_yaxis_transform(),ha='right',
             va='center',fontsize=6,color=INK,clip_on=False)
for r in REPS:
    top=max(yy for rr,_,yy in rows if rr==r)
    axA.text(-0.176,top+0.70,LBL[r],transform=axA.get_yaxis_transform(),ha='left',va='center',
             fontsize=6.5,fontweight='bold',color=INK)
    d=D[r]
    axA.text(1.00,top+0.70,'%d features, %d of %d distinct'%(d['features'],d['distinct'],d['total']),
             transform=axA.get_yaxis_transform(),ha='right',va='center',fontsize=5.8,color=MUT,
             clip_on=False)
axA.text(-0.018,ymax+0.30,'mean',transform=axA.get_yaxis_transform(),ha='right',va='bottom',
         fontsize=6,fontweight='bold')
axA.set_xlim(0,0.80); axA.set_xticks(np.arange(0,0.81,0.20)); axA.set_ylim(ymin,ymax)
axA.set_yticks([yy for _,_,yy in rows])
axA.set_yticklabels([('ec50 off' if l=='y_off' else 'ec50 on') for _,l,_ in rows])
axA.set_xlabel('test rows whose entity vector also occurs in training',labelpad=2)
axA.tick_params(axis='y',length=0,pad=34); axA.spines['left'].set_visible(False)

# ---------- b : nearest-neighbour distance, ECDF ----------
axB=fig.add_axes(rect(20,13,72,31))
for r in REPS:
    v=np.sort(np.array(D[r]['nn_y_off'])); f=np.arange(1,len(v)+1)/len(v)
    axB.step(v,f,where='post',color=C[r],lw=1.1,zorder=3)
axB.axhline(1.0,color=REF,lw=0.4,ls=(0,(3,2)),zorder=1)
axB.set_xlim(-0.07,2.00); axB.set_xticks(np.arange(0,2.01,0.5)); axB.set_ylim(0,1.04)
hb=[plt.Line2D([],[],color=C[r],lw=1.6) for r in REPS]
axB.legend(hb,[LBL[r] for r in REPS],fontsize=5.4,frameon=False,loc='lower right',
           handlelength=1.3,borderpad=0.1,labelspacing=0.3,handletextpad=0.5)
axB.set_xlabel('distance to nearest training entity',labelpad=1.5)
axB.set_ylabel('cumulative fraction of test rows',labelpad=2)
axB.tick_params(labelsize=6)

# ---------- c : duplicate-group sizes ----------
axC=fig.add_axes(rect(110,13,68,31))
wd=0.20
for i,r in enumerate(REPS):
    cnt=collections.Counter(D[r]['group_sizes'])
    xs=np.arange(1,10); ys=np.array([cnt.get(int(s),0)*s for s in xs])
    axC.bar(xs+(i-1.5)*wd,ys,width=wd,color=C[r],lw=0,zorder=3)
axC.set_xticks(np.arange(1,10)); axC.set_xlim(0.45,9.6)
axC.set_xlabel('size of the identical-vector group (1 = unique)',labelpad=1.5)
axC.set_ylabel('entities',labelpad=2); axC.tick_params(labelsize=6)
for x,yv,t in [(2,106,'a'),(2,50,'b'),(94,50,'c')]:
    fig.text(x/W,yv/H,t,fontsize=8,fontweight='bold',va='top',ha='left')
fig.savefig(_R+'/fig4/fig4.pdf'); fig.savefig(_R+'/fig4/fig4.png',dpi=300)
print('saved')
