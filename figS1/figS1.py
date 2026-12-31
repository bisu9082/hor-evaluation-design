"""Supplementary Fig. 1 - how much of the repetition in the receptor representation comes from
matching receptors to alignment rows by name, and whether correcting it moves the PCM-RF result."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
import matplotlib as mpl, matplotlib.pyplot as plt
MM=1/25.4; W=183.0; H=120.0
mpl.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic',
 'mathtext.bf':'Liberation Sans:bold','mathtext.cal':'Liberation Sans:italic',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':0.5,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.0,'ytick.major.size':2.0,
 'xtick.labelsize':6,'ytick.labelsize':6.5,'axes.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.dpi':600})
C={'pocket':'#28658A','residue table':'#444444'}; INK='#111111'; MUT='#5A5A5A'; REF='#A5A5A5'
D=json.load(open(_R+'/figS1/figS1_data.json'))
LEV=['name-matched','exact rows','exact rows + own sequence']; XL=['matched\nby name','76 on their\nexact rows','137 more read\nfrom sequence']
# guard: the plotted means must be the audited ones
exp={('pocket','name-matched','y_off'):0.608,('pocket','exact rows','y_off'):0.573,('pocket','exact rows + own sequence','y_off'):0.527,
     ('residue table','name-matched','y_off'):0.583,('residue table','exact rows','y_off'):0.465,('residue table','exact rows + own sequence','y_off'):0.296}
for (r,l,k),v in exp.items(): assert abs(np.mean(D['twin'][f'{r}|{l}'][k])-v)<6e-4,(r,l,k)
assert D['tiers']=={'name_exact':486,'other_exact':76,'none':137}
def rect(x,y,w,h): return [x/W,y/H,w/W,h/H]
rng=np.random.default_rng(11)
fig=plt.figure(figsize=(W*MM,H*MM))
for pi,(rep,x0) in enumerate([('pocket',17),('residue table',75)]):
    ax=fig.add_axes(rect(x0,72,48,43)); col=C[rep]; ax.tick_params(axis='x',labelsize=5.8)
    for li,(lab,off,fill) in enumerate([('y_off',-0.17,True),('y_on',0.17,False)]):
        means=[]
        for xi,lev in enumerate(LEV):
            v=np.array(D['twin'][f'{rep}|{lev}'][lab]); means.append(v.mean())
            ax.scatter(xi+off+rng.uniform(-0.07,0.07,len(v)),v,s=4,color=col,alpha=0.22,lw=0,zorder=2)
        xs=np.arange(3)+off
        ax.plot(xs,means,color=col,lw=0.8,ls='-' if fill else (0,(3,2)),zorder=3)
        ax.scatter(xs,means,s=22,marker='o',facecolor=col if fill else 'white',edgecolor=col,lw=1.0,zorder=4)
        for xi,m in enumerate(means):
            ax.text(xs[xi],m+(-0.034 if fill else 0.034),'%.3f'%m,fontsize=5.4,color=col,ha='center',va='top' if fill else 'bottom',zorder=5)
    ax.set_xlim(-0.6,2.6); ax.set_ylim(0.15,0.75); ax.set_xticks(range(3)); ax.set_xticklabels(XL,linespacing=1.15)
    ax.set_yticks([0.2,0.3,0.4,0.5,0.6,0.7])
    if pi==0: ax.set_ylabel('test rows whose receptor vector\nalso occurs in training',linespacing=1.2)
    r0=D['twin'][f'{rep}|{LEV[0]}']; r2=D['twin'][f'{rep}|{LEV[2]}']
    ax.text(0.02,1.03,rep+(' (65 columns)' if rep=='pocket' else ' (398 columns)'),transform=ax.transAxes,fontsize=7,fontweight='bold',color=col,va='bottom')
    ax.text(0.98,0.04 if rep=='pocket' else 0.93,'distinct vectors among 699\n%d, %d, %d'%tuple(D['twin'][f'{rep}|{l}']['distinct'] for l in LEV),transform=ax.transAxes,
            fontsize=5.6,color=MUT,ha='right',va='bottom' if rep=='pocket' else 'top',linespacing=1.25)
    fig.text((x0-13)/W,118/H,'ab'[pi],fontsize=9,fontweight='bold',va='top')
# legend for filled/open
axL=fig.add_axes(rect(17,60,104,6)); axL.axis('off'); axL.set_xlim(0,1); axL.set_ylim(0,1)
axL.scatter([0.02],[0.5],s=22,facecolor=MUT,edgecolor=MUT,lw=1); axL.text(0.04,0.5,'ec50 off',fontsize=6,va='center')
axL.scatter([0.17],[0.5],s=22,facecolor='white',edgecolor=MUT,lw=1); axL.text(0.19,0.5,'ec50 on',fontsize=6,va='center')
axL.text(0.33,0.5,'small points, one per fold; large markers, mean of 25',fontsize=6,va='center',color=MUT)
# ---------- c : sensitivity refit ----------
ax=fig.add_axes(rect(25,8,45,45)); lo,hi=0.74,0.90
ax.plot([lo,hi],[lo,hi],color=REF,lw=0.5,ls=(0,(3,2)),zorder=1)
for lab,fill in [('ec50_OFF',True),('ec50_ON',False)]:
    r=D['refit'][lab]; ax.scatter(r['main'],r['corrected'],s=11,facecolor=INK if fill else 'white',edgecolor=INK,lw=0.6,alpha=0.85,zorder=3)
    assert min(r['main']+r['corrected'])>lo and max(r['main']+r['corrected'])<hi
ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal',adjustable='box'); ax.set_xticks([0.75,0.80,0.85,0.90]); ax.set_yticks([0.75,0.80,0.85,0.90])
ax.set_xlabel('PCM-RF AUROC, matched by name'); ax.set_ylabel('PCM-RF AUROC,\n76 moved to exact rows',linespacing=1.2)
st=D['refit_stats']; assert abs(st['ec50_OFF|change']['mean']-0.0001)<5e-5 and abs(st['ec50_ON|change']['mean']-0.0001)<5e-5
ax.text(0.04,0.97,'mean change per fold\nec50 off  $+0.0001$\nec50 on   $+0.0001$',transform=ax.transAxes,fontsize=5.8,va='top',color=MUT,linespacing=1.3)
fig.text(10/W,56/H,'c',fontsize=9,fontweight='bold',va='top')

# ---------- d : residue-subset refit (S18) ----------
axd=fig.add_axes(rect(110,8,45,45)); lo2,hi2=lo,hi
axd.plot([lo2,hi2],[lo2,hi2],color=REF,lw=0.5,ls=(0,(3,2)),zorder=1)
for lab,fill in [('ec50_OFF',True),('ec50_ON',False)]:
    r=D['refit60'][lab]
    axd.scatter(r['main'],r['subset'],s=11,facecolor=INK if fill else 'white',
                edgecolor=INK,lw=0.6,alpha=0.85,zorder=3)
    assert min(r['main']+r['subset'])>lo2 and max(r['main']+r['subset'])<hi2
axd.set_xlim(lo2,hi2); axd.set_ylim(lo2,hi2); axd.set_aspect('equal',adjustable='box')
axd.set_xticks([0.75,0.80,0.85,0.90]); axd.set_yticks([0.75,0.80,0.85,0.90])
axd.set_xlabel('PCM-RF AUROC, 27-position subset')
axd.set_ylabel('PCM-RF AUROC,\n60-position subset',linespacing=1.2)
s60=D['refit60_stats']
assert abs(s60['ec50_OFF|change']['mean']-0.0024)<5e-5 and abs(s60['ec50_ON|change']['mean']+0.0113)<5e-5
axd.text(0.04,0.97,'mean change per fold\nec50 off  $+0.0024$\nec50 on   $-0.0113$',
         transform=axd.transAxes,fontsize=5.8,va='top',color=MUT,linespacing=1.3)
fig.text(95/W,56/H,'d',fontsize=9,fontweight='bold',va='top')
fig.savefig(_R+'/figS1/figS1.pdf'); fig.savefig(_R+'/figS1/figS1.png',dpi=200); print('saved')
