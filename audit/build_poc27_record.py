"""Record of the 27-position receptor encoding, built the way build_poc60.json is built.

The requested positions are read from the file that built the bundle rather than retyped here,
so the record cannot drift from the selection it describes. One position of the twenty-seven is
absent from the released residue table, which makes the realisation a twenty-six-position one;
the Supplementary Information states the equivalent fact for the sixty-position variant, so the
numbers behind both statements are recorded in the same form.

Usage: build_poc27_record.py
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re, json, numpy as np

SRC = _R+'/rebuild/build_features.py'
OUT = _R+'/poc60/build_poc27.json'

src = open(SRC).read()
m = re.search(r'poc27\s*=\s*(.+?)\nwant\s*=', src, re.S)
assert m, 'the poc27 selection is no longer written where this record reads it'
expr = m.group(1).replace('\\\n', ' ').replace('\\', ' ')
requested = sorted(round(float(x), 2) for x in re.findall(r'\d+\.\d+', expr))
assert len(requested) == len(set(requested)), 'the requested list repeats a position'

b = np.load(_R+'/rebuild/pcmrf_bundle_v3.npz', allow_pickle=True)
cols = [str(c) for c in b['RCOLS']]
present = [p for p in requested if any(c.startswith('Res%.2f' % p) for c in cols)]

out = dict(n_positions_requested=len(requested),
           n_positions_present=len(present),
           n_columns=int(len(b['poc27_sel'])),
           missing_positions=[p for p in requested if p not in present])
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out, indent=1))
