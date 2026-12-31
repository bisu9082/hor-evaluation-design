"""Build the poc60 receptor encoding from the same 398-column residue table the poc27 encoding uses.
Positions are taken verbatim from the authors' notebook (Response_to_odorants.ipynb)."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import numpy as np, json
b=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
RCOLS=[str(c) for c in b['RCOLS']]; RFEAT=b['RFEAT']
def seq(a,z):
    return [round(a+0.01*k,2) for k in range(int(round((z-a)/0.01))+1)]
poc60=[2.53,2.54,2.57,2.61]+seq(3.25,3.41)+[4.52,4.53,4.56,4.57,4.60]+seq(5.35,5.51)+\
      [6.44,6.45]+seq(6.47,6.56)+[7.35,7.38,7.39,7.41,7.42]
assert len(poc60)==len(set(poc60))
want={'Res%.2f%s'%(p,s) for p in poc60 for s in ('Comp','Polar','Vol')}
sel=[i for i,c in enumerate(RCOLS) if c in want]
# positions actually present in the released 398-column table
present=sorted({float(c[3:7]) for c in RCOLS if c in want})
out=dict(n_positions_requested=len(poc60),n_positions_present=len(present),
         n_columns=len(sel),poc27_columns=int(len(b['poc27_sel'])),
         missing_positions=[p for p in (round(x,2) for x in poc60) if p not in present])
np.save(_R+'/poc60/poc60_sel.npy',np.array(sel,dtype=int))
json.dump(out,open(_R+'/poc60/build_poc60.json','w'),indent=1)
print(json.dumps(out,indent=1))
# sanity: poc27 columns should be a subset of poc60 columns where positions overlap
p27=set(int(i) for i in b['poc27_sel']); p60=set(sel)
print('poc27 columns also in poc60:',len(p27&p60),'of',len(p27))
