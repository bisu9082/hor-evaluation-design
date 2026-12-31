"""Quantity-level audit of the manuscript body, by location.

audit23, audit24 and audit25 tie named quantities to the generating records, but they read the
claims document. The body was covered only by audit27, which asks whether a literal appears in
some record at all. Pointing the three check sets at the whole body is not enough either: a
quantity the body states in two places is still found when one of them has been altered.

This audit therefore runs the three check sets against each body file on its own and records,
for every quantity, the set of files that state it. The recorded map is body_quantity_map.json.
A quantity that stops being stated where it was stated is a failure. A quantity no file states
is not a fault, since the claims document carries quantities the manuscript never reports; those
are the entries whose file set is empty.

Usage: audit30.py [--list] [--rebuild]
  --rebuild rewrites the map from the current body. Only run it after a change you intended,
  and read the diff: rebuilding is how a real regression would be hidden.
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re,io,json,subprocess,sys,os

HOME=_R; RF=_PY
BODY=[HOME+'/ms/'+f for f in ('results.tex','methods.tex','discussion.tex','introduction.tex',
                              'abstract.tex','table1.tex','availability.tex')]+\
     [HOME+'/fig%d/caption_fig%d.tex'%(i,i) for i in (1,2,3,4,5)]
MAP=HOME+'/audit/body_quantity_map.json'

def checks_for(path):
    """Names the three check sets report as FOUND in one file."""
    tmp='/tmp/audit30_one.tex'
    io.open(tmp,'w',encoding='utf-8').write(io.open(path,encoding='utf-8').read())
    found=set(); absent=set()
    o=subprocess.run([RF,HOME+'/audit/audit23.py',tmp],capture_output=True,text=True).stdout
    for line in o.splitlines():
        m=re.match(r'^(\S.*?)\s{2,}([-+0-9.]+)\s+(FOUND|ABSENT)\s*$',line)
        if m: (found if m.group(3)=='FOUND' else absent).add('audit23/'+m.group(1).strip())
    o=subprocess.run([RF,HOME+'/audit/audit24.py',tmp],capture_output=True,text=True).stdout
    tot=re.search(r'checked (\d+)',o)
    ab={'audit24/'+m.group(1).strip() for m in
        (re.match(r'^ABSENT\s+(\S.*?)\s{2,}[-+0-9.]+\s*$',l) for l in o.splitlines()) if m}
    absent|=ab
    o=subprocess.run([RF,HOME+'/audit/audit25.py',tmp],capture_output=True,text=True).stdout
    m=re.search(r'required values missing: \[(.*?)\]',o,re.S)
    miss={'audit25/'+x for x in re.findall(r"'([^']+)'",m.group(1))} if m else set()
    return found,absent,miss

# audit24 and audit25 report only what is missing, so a file's found-set is the complement.
ALL24=None; ALL25=None
def universe():
    global ALL24,ALL25
    tmp='/tmp/audit30_empty.tex'; io.open(tmp,'w',encoding='utf-8').write('')
    o=subprocess.run([RF,HOME+'/audit/audit24.py',tmp],capture_output=True,text=True).stdout
    ALL24={'audit24/'+m.group(1).strip() for m in
           (re.match(r'^ABSENT\s+(\S.*?)\s{2,}[-+0-9.]+\s*$',l) for l in o.splitlines()) if m}
    o=subprocess.run([RF,HOME+'/audit/audit25.py',tmp],capture_output=True,text=True).stdout
    m=re.search(r'required values missing: \[(.*?)\]',o,re.S)
    ALL25={'audit25/'+x for x in re.findall(r"'([^']+)'",m.group(1))} if m else set()
universe()

where={}
for f in BODY:
    short=f.replace(HOME+'/','')
    found,absent,miss=checks_for(f)
    for k in found|(ALL24-absent)|(ALL25-miss):
        where.setdefault(k,[]).append(short)
where={k:sorted(v) for k,v in sorted(where.items())}

if '--rebuild' in sys.argv or not os.path.exists(MAP):
    json.dump(where,open(MAP,'w'),indent=1,sort_keys=True)
    print('map written: %d quantities'%len(where)); sys.exit(0)

rec=json.load(open(MAP))
lost=[(k,sorted(set(rec[k])-set(where.get(k,[])))) for k in rec if set(rec[k])-set(where.get(k,[]))]
gained=[(k,sorted(set(where[k])-set(rec.get(k,[])))) for k in where if set(where[k])-set(rec.get(k,[]))]
for k,fs in sorted(lost):  print('ABSENT  %-58s no longer stated in %s'%(k,', '.join(fs)))
if '--list' in sys.argv:
    for k,fs in sorted(gained): print('  now also stated in %s: %s'%(', '.join(fs),k))
print('quantities mapped %d | placements %d | lost %d | newly stated %d'%(
      len(rec),sum(len(v) for v in rec.values()),len(lost),len(gained)))
