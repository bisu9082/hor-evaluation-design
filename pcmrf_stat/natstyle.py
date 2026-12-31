"""Nature Portfolio figure style: 183 mm double column, 5-7 pt text, 0.25-1 pt strokes,
RGB, sans-serif (Liberation Sans is metrically identical to Arial), no background gridlines."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MM=1/25.4
W2=183*MM          # 7.205 in, double column
W15=136*MM
W1=89*MM
HMAX=170*MM
plt.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'],
 'mathtext.fontset':'custom','mathtext.rm':'Liberation Sans',
 'mathtext.it':'Liberation Sans','mathtext.bf':'Liberation Sans',
 'mathtext.cal':'Liberation Sans','mathtext.sf':'Liberation Sans','mathtext.tt':'Liberation Sans','mathtext.default':'regular',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'font.size':6.0,'axes.labelsize':6.0,'axes.titlesize':7.0,
 'xtick.labelsize':5.5,'ytick.labelsize':5.5,'legend.fontsize':5.5,
 'figure.titlesize':7.0,
 'axes.linewidth':0.5,'grid.linewidth':0.4,'lines.linewidth':0.8,
 'xtick.major.width':0.5,'ytick.major.width':0.5,
 'xtick.minor.width':0.4,'ytick.minor.width':0.4,
 'xtick.major.size':2.2,'ytick.major.size':2.2,
 'xtick.minor.size':1.3,'ytick.minor.size':1.3,
 'axes.grid':False,'legend.frameon':False,
 'axes.spines.top':False,'axes.spines.right':False,
 'figure.facecolor':'white','savefig.facecolor':'white',
 'patch.linewidth':0.5,'hatch.linewidth':0.4,
})
def save(fig,stem):
    fig.savefig(stem+'.pdf')
    fig.savefig(stem+'.png',dpi=600)
    return stem

def panel(ax,letter,header=None,x=-0.085,y=1.045):
    """Nature house style: panel labels are 8-pt bold, upright, lowercase a, b, c.
    An optional short header sits beside the letter in regular weight, black."""
    import matplotlib.transforms as mt
    ax.text(x,y,letter,transform=ax.transAxes,fontsize=8.0,fontweight='bold',
            va='bottom',ha='left',color='#000000')
    if header:
        off=mt.ScaledTranslation(11/72.,0,ax.figure.dpi_scale_trans)
        ax.text(x,y,header,transform=ax.transAxes+off,fontsize=6.0,
                va='bottom',ha='left',color='#000000')
