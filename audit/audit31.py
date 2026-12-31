"""Body values no other audit reads.

Two kinds are covered. Some quantities the manuscript prints in bold follow arithmetically
from the cohort, so no stage writes them to a record. Others are written to a figure's data
file, which audit23, audit24 and audit25 never read, so audit30 cannot tie the body to them
either. Both are recomputed or read here and compared with the sentence that states them.

audit/body_values_without_record.json lists what is still outside both kinds.

Usage: audit31.py
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json, re, io, sys

HOME = _R
coh = json.load(open(HOME + '/audit/cohort_stats.json'))
N = coh['records']                      # 27,231 records in the evaluation cohort
LABELS, SEEDS, K, HOLDOUT = 2, 5, 5, 0.10

cases = [  # (name, expected, pattern, file[, capture group])
    ('scored pairs over every pass', N * LABELS * SEEDS,
     r'all \\textbf\{([\d,{}]+)\} scored pairs', 'ms/methods.tex'),
    ('mean training pairs per fold', round(N * (K - 1) / K),
     r'mean of \\textbf\{([\d,{}]+)\} pairs per fold', 'ms/methods.tex'),
    ('mean pairs left for fitting', round(N * (K - 1) / K * (1 - HOLDOUT)),
     r'leaving a mean of \\textbf\{([\d,{}]+)\} pairs for fitting', 'ms/methods.tex'),
]
# the authors' alignment, counted from the file the deposit carries
fa = io.open(HOME + '/pcmrf/Sequence_alignment.fa', encoding='utf-8', errors='ignore').read()
cases.append(('receptors in the authors\' alignment', fa.count('>'),
              r'alignment of \\textbf\{([\d,{}]+)\} receptors', 'ms/methods.tex'))

# The marginal null's separation on each axis. prep1.py writes these to the figure's data
# file; nothing else reads that file, so without this the four numbers stand unchecked.
# The degrees of freedom the tests carry. It follows from the fold count, which the statistics
# file holds, and the Reporting Summary asks for it, so the body states it rather than leaving
# the reader to subtract.
cases.append(('degrees of freedom', json.load(open(HOME + '/stat25/stats_v25.json'))['constants']['J'] - 1,
              r'two-sided on \$J - 1 = \\textbf\{(\d+)\}\$ degrees of freedom', 'ms/methods.tex'))

# The bounds on what the eight refitted cells could have resolved. mde.py derives them from
# the same standard errors the reported P values use, so the body and the tests cannot drift
# apart; nothing else reads that record.
_md = json.load(open(HOME + '/stat25/mde_v25.json'))
MDEPAT = (r'reject runs from \\textbf\{([\d.]+)\} to\s*\\textbf\{([\d.]+)\} in AUROC'
          r'[^.]*?from \\textbf\{([\d.]+)\} to\s*\\textbf\{([\d.]+)\} in average precision')
for _i, _k in enumerate(('auroc_min', 'auroc_max', 'ap_min', 'ap_max')):
    cases.append(('detectable effect, %s' % _k, round(_md[_k], 3), MDEPAT, 'ms/results.tex', _i + 1))

# The abstract states the null's AUROC rounded to two places. audit23 checks the four-place
# value where the Results state it, and no check reads the abstract, so the rounded pair is
# tied here to the same record it is rounded from.
import glob as _g
_sv = json.load(open(HOME + '/stat25/stats_v25.json'))['null_auroc']
ABSPAT = r'itself reaches AUROC (\d\.\d\d) and (\d\.\d\d)'
for _i, _lab in enumerate(('ec50_OFF', 'ec50_ON')):
    cases.append(('null AUROC in the abstract, %s' % _lab,
                  round(float(_sv[_lab]), 2), ABSPAT, 'ms/abstract.tex', _i + 1))

d1 = json.load(open(HOME + '/fig1/fig1_data.json'))
MEDIANS = (r'median null score \\textbf\{([\d.]+)\} on positives against '
           r'\\textbf\{([\d.]+)\} on negatives under \\textsc\{ec50\\_off\}, and '
           r'\\textbf\{([\d.]+)\} against \\textbf\{([\d.]+)\} under \\textsc\{ec50\\_on\}')
for i, (key, word) in enumerate((('null_pos_med_y_off', 'positives, ec50_OFF'),
                                 ('null_neg_med_y_off', 'negatives, ec50_OFF'),
                                 ('null_pos_med_y_on',  'positives, ec50_ON'),
                                 ('null_neg_med_y_on',  'negatives, ec50_ON'))):
    cases.append(('median null score on %s' % word, round(d1[key], 3),
                  MEDIANS, 'ms/results.tex', i + 1))

def num(s):
    s = s.replace(',', '').replace('{', '').replace('}', '')
    return float(s) if '.' in s else int(s)

bad = 0
for case in cases:
    name, want, pat, f = case[:4]
    grp = case[4] if len(case) > 4 else 1
    txt = re.sub(r'\s*\n\s*', ' ', io.open(HOME + '/' + f, encoding='utf-8').read())
    m = re.search(pat, txt)
    if m is None:
        print('ABSENT  %-38s the sentence that states it is not in %s' % (name, f)); bad += 1; continue
    got = num(m.group(grp))
    ok = got == want
    if not ok:
        fmt = (lambda v: format(v, ',') if isinstance(v, int) else '%.3f' % v)
        print('ABSENT  %-38s body %s, record %s' % (name, fmt(got), fmt(want)))
        bad += 1
print('derived values checked %d | absent %d' % (len(cases), bad))
