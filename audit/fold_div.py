import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
# Runs deliberately under two scikit-learn versions (1.5.2 and 1.9.1) to measure their divergence; not pinned by design.
import numpy as np,sys,json
from sklearn.model_selection import StratifiedGroupKFold
import sklearn
z=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
ridx=z['ridx']; out={}
for lab in ['y_off','y_on']:
    y=z[lab]; sizes=[]
    for seed in [42,0,1,7,2025]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros((len(y),1)),y,ridx):
            sizes.append(int(len(te)))
    out[lab]=sizes
json.dump({'v':sklearn.__version__,'sizes':out},open(sys.argv[1],'w'))
