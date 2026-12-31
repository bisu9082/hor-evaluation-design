"""Table 1 generated from stats_v25.json so the manuscript table cannot drift from the statistics."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json
S=json.load(open(_R+'/stat25/stats_v25.json')); c=S['cells']
def fp(p):
    if p<1e-3: 
        m,e=('%.0e'%p).split('e'); return '$%s\\times10^{%d}$'%(m,int(e))
    return '$%.3f$'%p
def fq(k):
    v=c[k]
    return '$%.3f$'%v['q'] if 'q' in v else 'n.a.'
def row(arm,lab,key):
    a=c['%s|%s|AUROC'%(key,lab)]; b=c['%s|%s|AP'%(key,lab)]
    return ' & '.join([arm,'\\textsc{%s}'%lab.split('_')[1].lower(),
        '$%+.4f$'%a['d'], '[$%+.3f$, $%+.3f$]'%(a['lo'],a['hi']), fp(a['P']), fq('%s|%s|AUROC'%(key,lab)),
        '$%+.4f$'%b['d'], fp(b['P']), fq('%s|%s|AP'%(key,lab)), '%d/25'%a['pos']])+'\\\\'
L=[]
L.append('\\begin{table}[htbp]\\centering\\scriptsize')
L.append('\\setlength{\\tabcolsep}{3pt}')
L.append('\\caption{\\textbf{Each model-and-label cell against the marginal null.} $\\Delta$ is the model minus the null on the same fold, averaged over the $J = 25$ folds of one label. Confidence intervals and $P$ values use the Nadeau--Bengio corrected resampled $t$ statistic in the variance form the analysis protocol writes, $s^{2}(1/J + n_{\\mathrm{test}}/n_{\\mathrm{train}})$, which at $K = 5$ inflates the standard error by $2.693\\times$. Holm correction $q$ runs within each refit arm\'s family of four cells, those being the two metrics crossed with the two labels; the published-weight rows are a separate question, so no $q$ is given for them. The last column counts folds in which the model\'s AUROC exceeds the null\'s. PCM-RF has no published-weight row because its authors release no fitted model (Methods).}')
L.append('\\label{tab:six}')
L.append('\\begin{tabular}{llrcrrrrrr}')
L.append('\\toprule')
L.append(' & & \\multicolumn{4}{c}{AUROC} & \\multicolumn{3}{c}{Average precision} & \\\\')
L.append('\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}')
L.append('Arm & Label & $\\Delta$ & 95\\% CI & $P$ & $q$ & $\\Delta$ & $P$ & $q$ & folds $>$ null\\\\')
L.append('\\midrule')
L.append('PCM-RF, published weights & \\multicolumn{9}{l}{not estimable: no fitted model is released}\\\\')
L.append(row('PCM-RF, refit here','ec50_OFF','PCM-RF, refit here'))
L.append(row('PCM-RF, refit here','ec50_ON','PCM-RF, refit here'))
L.append('\\addlinespace')
L.append(row('MolOR, published weights','ec50_OFF','MolOR, published weights'))
L.append(row('MolOR, published weights','ec50_ON','MolOR, published weights'))
L.append(row('MolOR, refit here','ec50_OFF','MolOR, refit here'))
L.append(row('MolOR, refit here','ec50_ON','MolOR, refit here'))
L.append('\\bottomrule\\end{tabular}\\end{table}')
open(_R+'/ms/table1.tex','w').write('\n'.join(L)+'\n')
print('\n'.join(L[9:17]))
