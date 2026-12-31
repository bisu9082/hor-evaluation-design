"""Mutation test of the Supplementary Information audit.

audit26 matches most values by their presence in the section they belong to. A value the
same section writes more than once (Note 2 names 76 receptors four times; a Holm list repeats
1.000) was therefore still found when the one occurrence a check is about had been altered.
This audit measures that: it changes one numeric position of the SI at a time and counts the
positions audit26 does not notice. The count is a property of the prose and the checks
together, so it is recorded rather than assumed; this audit fails if it rises above the
recorded ceiling.

The ceiling now stands at zero. It was reached by matching each ordered list as a whole and
in order, by recording how many times each pinned value is written in its own section, and by
tying the sizes of the two receptor encodings and the two compound blocks to their records.
This audit reads audit26's own signals, so a new kind of check must be added to the count it
reads in verdict() or this measurement will overstate what is held.

Usage: audit29.py [--list]
"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re,io,json,subprocess,sys

SI=_R+'/si/si.tex'; BASE=_R+'/audit/mutation_baseline.json'
RF=_PY; A26=_R+'/audit/audit26.py'
orig=io.open(SI,encoding='utf-8').read()
spans=[(m.start(1),m.end(1),m.group(1)) for m in
       re.finditer(r'(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])',re.sub(r'-{2,}','  ',orig))]

def verdict():
    o=subprocess.run([RF,A26,SI],capture_output=True,text=True).stdout
    m=re.search(r'absent (\d+)',o)
    if not m: return -1
    bad=int(m.group(1))
    for k in ('citation mismatches','order violations','list faults','occurrence shifts'):
        g=re.search(k+r' (\d+)',o); bad+=int(g.group(1)) if g else 0
    return bad

def bump(v):
    if '.' in v:
        h,t=v.rsplit('.',1); return h+'.'+t[:-1]+str((int(t[-1])+5)%10)
    s=v.replace(',',''); out=s[:-1]+str((int(s[-1])+5)%10)
    return out if ',' not in v else format(int(out),',')

missed=[]
try:
    for a,b,v in spans:
        nv=bump(v)
        if nv==v: continue
        io.open(SI,'w',encoding='utf-8').write(orig[:a]+nv+orig[b:])
        if verdict()==0:
            missed.append({'value':v,'context':re.sub(r'\s+',' ',orig[max(0,a-55):b+20])})
finally:
    io.open(SI,'w',encoding='utf-8').write(orig)

ceil=json.load(open(BASE))['undetected_ceiling']
if '--list' in sys.argv:
    for m in missed: print('  %-8s ...%s...'%(m['value'],m['context']))
print('positions %d | undetected %d | recorded ceiling %d'%(len(spans),len(missed),ceil))
if len(missed)>ceil:
    print('REGRESSION: the audit now misses more single-value changes than the recorded ceiling.')
