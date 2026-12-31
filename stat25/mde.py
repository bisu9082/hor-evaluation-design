"""The effect this design could have detected, cell by cell.

Seven of the eight refitted cells are failures to reject rather than demonstrations of
equality, and the equivalence tests resolve none of them at the primary margin. A reader
cannot judge what that leaves open without knowing how large a difference the design would
have found. This computes, for each refitted cell, the smallest true difference that a
two-sided test at alpha would reject with the stated power, using the same standard error the
reported P values use, which carries the Nadeau-Bengio variance in the protocol's form.

The standard error is read from the statistics file rather than recomputed, so the number
reported here and the number behind the reported P value are the same quantity.

Usage: mde.py
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json
from scipy import stats

HOME = _R
ALPHA = 0.05
POWER = 0.80

S = json.load(open(HOME + '/stat25/stats_v25.json'))
J = S['constants']['J']
df = J - 1
k = stats.t.ppf(1 - ALPHA / 2, df) + stats.t.ppf(POWER, df)

out = {'alpha': ALPHA, 'power': POWER, 'df': df, 'multiplier': k, 'cells': {}}
for name, c in S['cells'].items():
    if 'refit here' not in name:
        continue
    out['cells'][name] = {'se': c['se'], 'mde': k * c['se'], 'd': c['d']}

au = [v['mde'] for n, v in out['cells'].items() if n.endswith('AUROC')]
ap = [v['mde'] for n, v in out['cells'].items() if n.endswith('AP')]
out['auroc_min'], out['auroc_max'] = min(au), max(au)
out['ap_min'], out['ap_max'] = min(ap), max(ap)

json.dump(out, open(HOME + '/stat25/mde_v25.json', 'w'), indent=1)
print('alpha %.2f power %.2f df %d multiplier %.4f' % (ALPHA, POWER, df, k))
for n, v in sorted(out['cells'].items()):
    print('  %-42s se %.4f  MDE %.4f  (observed %+.4f)' % (n, v['se'], v['mde'], v['d']))
print('AUROC MDE range %.3f to %.3f | AP MDE range %.3f to %.3f'
      % (out['auroc_min'], out['auroc_max'], out['ap_min'], out['ap_max']))
