"""Audit of the manuscript body: every numeric literal in the body and the main-figure captions
must be traceable, either because an audited document (claims, Supplementary Information) also
states it, or because it appears in a generating output on disk. Anything else is an orphan and
must be listed in body_allowlist.json with a reason.

Usage: audit27.py [--list]     --list also prints the traceable ones and where they came from"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re,io,json,glob,sys,collections

BODY=[_R+'/ms/abstract.tex',_R+'/ms/introduction.tex',_R+'/ms/results.tex',
      _R+'/ms/discussion.tex',_R+'/ms/methods.tex',_R+'/ms/availability.tex']+\
     [_R+'/fig%d/caption_fig%d.tex'%(i,i) for i in (1,2,3,4,5)]
DOCS=[_R+'/proto25/claims_v25.tex',_R+'/si/si.tex',_R+'/figS1/caption_figS1.tex']
# Only files a script wrote as its recorded output count as provenance. Per-fold and per-row CSVs
# are deliberately excluded: a small integer occurs in almost any table by chance, and a coincidental
# match is not a source. A number that no record carries belongs in body_allowlist.json with a reason.
DATA=sum([glob.glob(p) for p in (_R+'/stat25/*.json',_R+'/audit/*.json',
          _R+'/fig*/*_data.json',_R+'/poc60/*.json',
          _R+'/env/*.json')],[])

def strip(t):
    # \url holds an address, not a quantity of the study. The numbers inside one
    # (a DOI, a postcode, a year in a path) have no record to be traced to and are
    # not claims the paper makes, so they are removed before the literals are read.
    # Reference identifiers are audit28's subject, not this audit's.
    t=re.sub(r'\\url\{[^}]*\}',' ',t)
    t=re.sub(r'\\(cite|ref|label)\{[^}]*\}',' ',t)
    return t.replace('{,}','').replace(',','')
def canon(x): return '%.10g'%abs(float(x))
def dec(lit): return len(lit.split('.')[1]) if '.' in lit else 0
def lits(t): return re.findall(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])',strip(t))

body=collections.defaultdict(set); prec={}
for f in BODY:
    for v in lits(io.open(f,encoding='utf-8').read()):
        k=canon(v); body[k].add(f.split('/')[-1]); prec[k]=max(prec.get(k,0),dec(v))
docs=set()
for f in DOCS: docs|={canon(v) for v in lits(io.open(f,encoding='utf-8').read())}

# Keyed by (decimals, value): a literal is compared at the precision the manuscript wrote it in,
# so 0.671 in the text is matched against sources rounded to three decimals and not against 0.7 or 1.
pool=collections.defaultdict(set)
def note(val,src):
    for p in range(5):
        pool[(p,'%.10g'%round(abs(float(val)),p))].add(src)
def walk(o,src):
    if isinstance(o,dict):
        for v in o.values(): walk(v,src)
    elif isinstance(o,list):
        for v in o: walk(v,src)
    elif isinstance(o,(int,float)): note(o,src)
for f in DATA:
    s=f.split('/')[-1]
    try:
        if f.endswith('.json'): walk(json.load(open(f)),s)
        else:
            for v in re.findall(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w])',io.open(f,encoding='utf-8',errors='ignore').read()): note(v,s)
    except Exception: pass

allow=json.load(open(_R+'/audit/body_allowlist.json'))
orphan=[]; traced=[]
for v,where in sorted(body.items(),key=lambda kv:float(kv[0])):
    srcs=set(pool.get((min(prec.get(v,0),4),v),()))
    if v in docs: srcs.add('an audited document')
    if v in allow: traced.append((v,'allowlisted: '+allow[v],where,0))
    elif srcs:     traced.append((v,'; '.join(sorted(srcs)[:3])+(' (+%d more)'%(len(srcs)-3) if len(srcs)>3 else ''),where,len(srcs)))
    else:          orphan.append((v,where))

amb=[t for t in traced if t[3]>1]
uniq=[t for t in traced if t[3]==1]
if '--list' in sys.argv:
    for v,src,where,n in traced: print('  %-10s n=%-3d %-44s %s'%(v,n,src[:44],', '.join(sorted(where))))
    print()
if '--ambiguous' in sys.argv:
    print('values that match more than one source, so the match alone does not identify the quantity:')
    for v,src,where,n in sorted(amb,key=lambda t:-t[3]):
        print('  %-10s matches %2d sources   %s'%(v,n,', '.join(sorted(where))))
    print()
for v,where in orphan: print('ORPHAN  %-10s only in %s'%(v,', '.join(sorted(where))))
nallow=sum(1 for t in traced if t[3]==0)
print('body literals %d | absent %d | allowlisted %d | matched by exactly one source %d | matched by several %d'%(
      len(body),len(orphan),nallow,len(uniq),len(amb)))
print('A match is on the value alone, so a value matched by several sources is not identified by this audit;')
print('audit23 to audit26 are what tie a quantity to its value. Run with --ambiguous to see those values.')
