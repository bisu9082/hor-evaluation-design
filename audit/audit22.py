"""Check every inferential number in claims v2.2 against stats_v22.json."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json,re,sys
d=json.load(open(_R+'/stat22/stats_v22.json'))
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
must={'0.535':'PCM-RF OFF AUROC P','0.603':'PCM-RF ON AUROC P','0.712':'MolOR OFF AUROC P',
      '0.037':'MolOR ON AUROC P','0.861':'L1 ON AUROC P','0.759':'PCM-RF Holm q','0.112':'MolOR AUROC q',
      '0.033':'MolOR AP q','0.001':'TOST PCM-RF ON 0.05','0.029':'TOST MolOR OFF 0.05',
      '0.147':'TOST PCM-RF ON 0.02','0.286':'TOST MolOR OFF 0.02','0.566':'TOST PCM-RF OFF 0.01',
      '0.386':'TOST PCM-RF OFF 0.02','0.054':'TOST PCM-RF OFF 0.05','0.394':'TOST PCM-RF ON 0.01',
      '0.461':'TOST MolOR OFF 0.01','0.961':'TOST MolOR ON 0.01','0.922':'TOST MolOR ON 0.02','0.640':'TOST MolOR ON 0.05',
      '-0.116':'CI lo MolOR ON','-0.004':'CI hi MolOR ON','-0.032':'CI lo PCM-RF ON','0.019':'CI hi PCM-RF ON'}
miss=[f'{v} ({k})' for k,v in must.items() if k not in txt]
print('required values missing:', miss if miss else 'none')
