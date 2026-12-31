"""Check every inferential number in claims v2.5 against stats_v25.json."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json,re,sys
d=json.load(open(_R+'/stat25/stats_v25.json'))
txt=open(sys.argv[1],encoding='utf-8').read()
for _ in range(3): txt=re.sub(r'\\cl\{((?:[^{}]|\{[^{}]*\})*)\}',r'\1',txt)
chk=[]
for k,v in d['cells'].items():
    a,l,m=k.split('|'); tag=f'{a[:6]} {l[5:]} {m}'
    chk.append((tag+' d','%+.4f'%v['d'])); chk.append((tag+' P','%.3f'%v['P']))
    if 'q' in v: chk.append((tag+' q','%.3f'%v['q']))
for k,v in d['tost'].items():
    for mg,p in v.items(): chk.append((f'TOST {k[:6]} {k.split("|")[1][5:]} d={mg}','%.3f'%p))
for k,v in d['layer_gap'].items(): chk.append((f'gap {k} q','%.4g'%v['q']))
ok=bad=0
for tag,val in chk:
    hit = val in txt or val.lstrip('+') in txt
    if hit: ok+=1
    else: bad+=1
print('values present in text: %d | not found: %d  (not-found is fine when the document does not state that quantity)'%(ok,bad))
# the critical ones the document DOES state
# required = quantities the claims document states: AUROC P (Table 1), Holm q (C4), TOST at three margins, two CIs
must={"0.417": "PCM-RF, refit here|ec50_OFF|AUROC P","1.000": "MolOR, refit here|ec50_OFF|AP Holm q","0.736": "PCM-RF, refit here|ec50_OFF|AP Holm q","0.671": "PCM-RF, refit here|ec50_ON|AUROC P","0.712": "MolOR, refit here|ec50_OFF|AUROC P","0.037": "MolOR, refit here|ec50_ON|AUROC P","0.112": "MolOR, refit here|ec50_ON|AUROC Holm q","0.033": "MolOR, refit here|ec50_ON|AP Holm q","0.861": "MolOR, published weights|ec50_ON|AUROC P","0.628": "TOST PCM-RF, refit here|ec50_OFF d=0.01","0.435": "TOST PCM-RF, refit here|ec50_OFF d=0.02","0.056": "TOST PCM-RF, refit here|ec50_OFF d=0.05","0.272": "TOST PCM-RF, refit here|ec50_ON d=0.01","0.055": "TOST PCM-RF, refit here|ec50_ON d=0.02","0.461": "TOST MolOR, refit here|ec50_OFF d=0.01","0.286": "TOST MolOR, refit here|ec50_OFF d=0.02","0.029": "TOST MolOR, refit here|ec50_OFF d=0.05","0.961": "TOST MolOR, refit here|ec50_ON d=0.01","0.922": "TOST MolOR, refit here|ec50_ON d=0.02","0.640": "TOST MolOR, refit here|ec50_ON d=0.05","0.016": "CI lower PCM-RF, refit here|ec50_ON|AUROC","0.024": "CI upper PCM-RF, refit here|ec50_ON|AUROC","0.116": "CI lower MolOR, refit here|ec50_ON|AUROC","0.004": "CI upper MolOR, refit here|ec50_ON|AUROC"}
miss=[f'{v} ({k})' for k,v in must.items() if k not in txt]
print('required values missing:', miss if miss else 'none')
