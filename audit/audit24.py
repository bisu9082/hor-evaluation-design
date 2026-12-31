"""Audit of the row-matching numbers (C5 three levels, S8, S16) and the residue-subset refit (C5, S18)
against their generating outputs."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json, re,re,sys,numpy as np,pandas as pd
txt=open(sys.argv[1],encoding='utf-8').read()
for _ in range(3): txt=re.sub(r'\\cl\{((?:[^{}]|\{[^{}]*\})*)\}',r'\1',txt)
txt=txt.replace('$','')
D=json.load(open(_R+'/figS1/figS1_data.json')); S=json.load(open(_R+'/audit/pcmrf_exact76_stats.json')); A=json.load(open(_R+'/audit/assign_rows.json'))
rm=pd.read_csv(_R+'/audit/row_match_check.csv'); res=[]
TOK={m.group(0).replace(',','') for m in re.finditer(r'[-+]?\d[\d,]*(?:\.\d+)?',re.sub(r'-{2,}',' ',txt))}
def chk(t,v,f): s=f%v; res.append((t,s,s.replace(',','') in TOK))
for k,v in D['twin'].items():
    for lab in ['y_off','y_on']: chk('twin %s %s'%(k,lab),np.mean(v[lab]),'%.3f')
    chk('shared '+k,v['shared'],'%d')
for k,v in D['tiers'].items(): chk('tier '+k,v,'%d')
chk('anchoring cell rate',A['validation']['cell_rate'],'%.4f'); chk('anchoring rows exact',A['validation']['row_exact'],'%d')
chk('rows used',pd.read_csv(_R+'/audit/assign_rows.csv').name_matched_row.nunique(),'%d')
for lab in ['ec50_OFF','ec50_ON']:
    chk('refit dAUROC '+lab,S[lab+'|AUROC']['d'],'%+.4f'); chk('refit P '+lab,S[lab+'|AUROC']['P'],'%.3f'); chk('refit q AUROC '+lab,S[lab+'|AUROC']['q'],'%.3f'); chk('refit q AP '+lab,S[lab+'|AP']['q'],'%.3f')
    for m in ['0.01','0.02','0.05']: chk('refit TOST %s %s'%(lab,m),S[lab+'|tost'][m],'%.3f')
    chk('refit change '+lab,S[lab+'|change']['mean'],'%+.4f')
chk('largest change (by magnitude)',max([S[l+'|change'][k] for l in ('ec50_OFF','ec50_ON') for k in ('min','max')],key=abs),'%+.4f')
# receptors and pairs whose pocket vector changes when the 76 are moved to their exact rows
_z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True); _ro={int(r):int(i) for r,i in zip(_z['rid'],_z['ridx'])}; _c=sorted(_ro)
_old=_z['RFEAT'][[_ro[c] for c in _c]].astype(float)[:,_z['poc27_sel']]; _new=np.load(_R+'/audit/pocket65_exact76.npy')
_ch=~np.isclose(_old,_new).all(1); chk('receptors with changed pocket vector',int(_ch.sum()),'%d'); chk('pairs affected',int(np.isin(_z['rid'],np.array(_c)[_ch]).sum()),'%d')
# ---- residue-subset refit (S18) and the 60-position encoding in C5 ----
P=json.load(open(_R+'/audit/pcmrf_poc60_stats.json'))
F=json.load(open(_R+'/fig4/fig4_data.json'))['pocket 60']
chk('poc60 columns',F['features'],'%d'); chk('poc60 distinct',F['distinct'],'%d'); chk('poc60 shared',F['shared'],'%d')
_b=json.load(open(_R+'/poc60/build_poc60.json'))
chk('poc60 positions present',_b['n_positions_present'],'%d')
chk('poc60 positions requested',_b['n_positions_requested'],'%d')
_p60=pd.read_csv(_R+'/audit/pcmrf_poc60_by_receptor.csv')
chk('poc60 folds',len(_p60),'%d')
chk('poc60 feature count',F['features']+175,'%d')
chk('main arm feature count',65+175,'%d')
for lab,k in [('ec50_OFF','twin_y_off'),('ec50_ON','twin_y_on')]:
    chk('poc60 twin '+lab,np.mean(F[k]),'%.3f')
for lab in ['ec50_OFF','ec50_ON']:
    for met in ['AUROC','AP']:
        chk('poc60 d%s %s'%(met,lab),P[lab+'|'+met]['d'],'%+.4f')
        chk('poc60 P %s %s'%(met,lab),P[lab+'|'+met]['P'],'%.3f')
        chk('poc60 q %s %s'%(met,lab),P[lab+'|'+met]['q'],'%.3f')
    for m in ['0.01','0.02','0.05']: chk('poc60 TOST %s %s'%(lab,m),P[lab+'|tost'][m],'%.3f')
    chk('poc60 change mean '+lab,P[lab+'|change']['mean'],'%+.4f')
    chk('poc60 folds up '+lab,P[lab+'|change']['folds_up'],'%d')
    chk('poc60 paired P '+lab,P[lab+'|change']['paired']['P'],'%.3f')
chk('poc60 largest single change',min([P[l+'|change'][k] for l in ('ec50_OFF','ec50_ON') for k in ('min','max')],key=lambda v:-abs(v)),'%+.4f')
# the folds must be the pinned ones; this is asserted, not matched against text
assert P['fold_check']['max_null_diff']==0.0 and P['fold_check']['n_identical'], 'poc60 folds differ from the main run'

bad=[r for r in res if not r[2]]
for t,s,ok in bad: print('ABSENT  %-50s %s'%(t,s))
print('checked %d | found %d | absent %d'%(len(res),len(res)-len(bad),len(bad)))
