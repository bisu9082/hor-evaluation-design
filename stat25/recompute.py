"""Single source for every inferential number in the manuscript, computed with the
variance form the analysis protocol writes:  Var = s^2 (1/J + n_test/n_train).
At K=5 the ratio n_test/n_train is 0.25, giving a 2.693x inflation of the
standard error.  The superseded scripts used s^2 (1/J + rho/(1-rho)) with
rho = 0.25, i.e. a ratio of 1/3 and a 3.055x inflation.
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, pandas as pd, json
from scipy import stats
S=_R+'/pcmrf_stat/'
C_PROTO = 0.25            # n_test/n_train at K = 5
C_OLD   = 0.25/0.75       # rho/(1-rho) with rho = 0.25
J = 25

def nb(x, c=C_PROTO):
    x = np.asarray(x, float); n = len(x); assert n == J, n
    se = x.std(ddof=1)*np.sqrt(1/n + c); h = stats.t.ppf(0.975, n-1)*se
    return dict(d=x.mean(), lo=x.mean()-h, hi=x.mean()+h, se=se,
                P=2*stats.t.sf(abs(x.mean()/se), n-1), pos=int((x > 0).sum()))
def holm(ps):
    ps = np.asarray(ps, float); k = len(ps); o = np.argsort(ps); q = np.empty(k); r = 0.
    for i, ix in enumerate(o): r = max(r, (k-i)*ps[ix]); q[ix] = min(1., r)
    return q
def tost(x, margin, c=C_PROTO):
    x = np.asarray(x, float); n = len(x)
    se = x.std(ddof=1)*np.sqrt(1/n + c); m = x.mean()
    return max(stats.t.sf((m+margin)/se, n-1), stats.t.cdf((m-margin)/se, n-1))

pr = pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv')
mo = pd.read_csv(S+'molor_retrain_by_receptor.csv')
x3 = pd.read_csv(S+'x3_molor_subset.csv')
ARMS = [('PCM-RF, refit here', pr), ('MolOR, refit here', mo), ('MolOR, published weights', x3)]
LAB  = ['ec50_OFF', 'ec50_ON']; MET = [('AUROC','d_auroc'), ('AP','d_ap')]
out = {'constants': dict(c_protocol=C_PROTO, c_superseded=C_OLD, J=J,
        inflation_protocol=float(np.sqrt(1+J*C_PROTO)), inflation_superseded=float(np.sqrt(1+J*C_OLD)),
        rho_equivalent_of_protocol=C_PROTO/(1+C_PROTO))}

cells = {}
for arm, df in ARMS:
    fam = []
    for lab in LAB:
        for met, col in MET:
            r = nb(df[df.label == lab][col].values)
            r['n_folds'] = int((df.label == lab).sum()); cells[(arm,lab,met)] = r; fam.append((lab,met,r['P']))
    if arm != 'MolOR, published weights':                 # layer-two families only
        q = holm([p for _,_,p in fam])
        for (lab,met,_), qq in zip(fam, q): cells[(arm,lab,met)]['q'] = float(qq)
out['cells'] = {f'{a}|{l}|{m}': v for (a,l,m), v in cells.items()}

# equivalence, all three margins the protocol lists, every cell
out['tost'] = {}
for arm, df in ARMS:
    for lab in LAB:
        d = df[df.label == lab].d_auroc.values
        out['tost'][f'{arm}|{lab}'] = {str(m): float(tost(d, m)) for m in (0.01, 0.02, 0.05)}

# layer gap: published weights minus refit, same folds (Fig 3 family of four)
k = ['label','seed','fold']; g = x3.merge(mo, on=k, suffixes=('_1','_2'))
assert len(g) == 50 and np.abs(g.auroc_null_1 - g.auroc_null_2).max() == 0
gap = {}; fam = []
for lab in LAB:
    s = g[g.label == lab]
    for met, c1, c2 in [('AUROC','auroc_molor','auroc_molor_rt'), ('AP','ap_molor','ap_molor_rt')]:
        r = nb((s[c1] - s[c2]).values); gap[(lab,met)] = r; fam.append(r['P'])
for (kk, r), qq in zip(gap.items(), holm(fam)): r['q'] = float(qq)
out['layer_gap'] = {f'{l}|{m}': v for (l,m), v in gap.items()}

# rho sensitivity grid, with the protocol point marked
grid = np.round(np.arange(0, 0.751, 0.025), 3)
out['rho_grid'] = {'rho': grid.tolist(), 'protocol_rho': C_PROTO/(1+C_PROTO), 'cells': {}}
for arm, df in ARMS:
    for lab in LAB:
        d = df[df.label == lab].d_auroc.values
        out['rho_grid']['cells'][f'{arm}|{lab}'] = [float(nb(d, r/(1-r))['P']) for r in grid]

# null AUROC, unchanged
out['null_auroc'] = {l: float(pr[pr.label == l].auroc_null.mean()) for l in LAB}
json.dump(out, open(_R+'/stat25/stats_v25.json','w'), indent=1, default=float)

f = out['constants']; print('inflation  protocol %.3fx | superseded %.3fx | protocol form == rho %.4f'
      % (f['inflation_protocol'], f['inflation_superseded'], f['rho_equivalent_of_protocol']))
print('\n%-26s %-9s %-7s %7s %7s %7s  %s' % ('arm','label','metric','d','P','q','CI'))
for (a,l,m), v in cells.items():
    print('%-26s %-9s %-7s %+.4f %7.3f %7s  [%+.3f,%+.3f] %2d/25'
          % (a, l[5:], m, v['d'], v['P'], ('%.3f'%v['q']) if 'q' in v else '-', v['lo'], v['hi'], v['pos']))
print('\nTOST, three margins')
for k2, v in out['tost'].items():
    print('  %-38s 0.01 %.3f | 0.02 %.3f | 0.05 %.3f' % (k2, v['0.01'], v['0.02'], v['0.05']))
print('\nlayer gap (published minus refit)')
for k2, v in out['layer_gap'].items():
    print('  %-16s %+.4f [%+.3f,%+.3f] P=%.3g q=%.3g %2d/25' % (k2, v['d'], v['lo'], v['hi'], v['P'], v['q'], v['pos']))
