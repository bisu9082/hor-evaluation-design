"""Run every audit and drift check, and fail if any of them fails.

Usage: run_all.py [--full] [claims.tex] [si.tex]
  default  four audits, the Table 1 drift check, and the two figure guards that only read JSON
  --full   also re-derives the fold-dependent figure data and re-queries the
           reference registries (slower; use before a deposit or a submission)

Exit status is 0 only when everything passes, so this can gate a deposit or a submission."""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import subprocess,sys,re,shutil,filecmp,os

args=[a for a in sys.argv[1:] if not a.startswith('--')]
FULL='--full' in sys.argv
CLAIMS = args[0] if len(args)>0 else _R+'/proto25/claims_v25.tex'
SI     = args[1] if len(args)>1 else _R+'/si/si.tex'
RF     = _PY      # pinned scikit-learn 1.5.2
SYS    = 'python3'                            # has matplotlib
HOME   = _R

def placements(out):
    m=re.search(r'quantities mapped (\d+) \| placements (\d+) \| lost (\d+)',out)
    if not m: return False,'no summary line'
    if int(m.group(3)): return False,'%s quantity placements lost'%m.group(3)
    return True,'%s quantities verified against the records in %s places'%(m.group(1),m.group(2))

def mutation(out):
    m=re.search(r'undetected (\d+) \| recorded ceiling (\d+)',out)
    if not m: return False,'no summary line'
    got,ceil=int(m.group(1)),int(m.group(2))
    if got>ceil: return False,'%d undetected, ceiling %d'%(got,ceil)
    return True,'%d of the SI\'s numeric positions change undetected (ceiling %d)'%(got,ceil)

def counts(out):
    m=re.search(r'absent (\d+)',out)
    if not m: return False,'no summary line'
    if int(m.group(1)): return False,'%s values absent'%m.group(1)
    c=re.search(r'citation mismatches (\d+)',out)
    if c and int(c.group(1)): return False,'%s citation mismatches'%c.group(1)
    v=re.search(r'order violations (\d+)',out)
    if v and int(v.group(1)): return False,'%s supplementary citation order violations'%v.group(1)
    v=re.search(r'list faults (\d+)',out)
    if v and int(v.group(1)): return False,'%s ordered list(s) in the SI do not match the record'%v.group(1)
    v=re.search(r'occurrence shifts (\d+)',out)
    if v and int(v.group(1)): return False,'%s SI value(s) written a different number of times than recorded'%v.group(1)
    sm=[l for l in out.strip().splitlines() if 'checked' in l]
    return True,(sm[-1] if sm else out.strip().splitlines()[-1])

def body_orphans(out):
    m=re.search(r'absent (\d+)',out)
    if not m: return False,'no summary line'
    if int(m.group(1)): return False,'%s body values with no source'%m.group(1)
    u=re.search(r'exactly one source (\d+)',out); a=re.search(r'by several (\d+)',out)
    return True,'no orphan; %s values uniquely sourced, %s matched by several'%(
        u.group(1) if u else '?', a.group(1) if a else '?')

def refs_ident(out):
    m=re.search(r'failures (\d+)',out)
    if not m: return False,'no summary line'
    if int(m.group(1)): return False,'%s reference entries failed'%m.group(1)
    c=re.search(r'registry-checked (\d+)',out); mn=re.search(r'manually confirmed (\d+)',out)
    ct=re.search(r'cited (\d+) of (\d+)',out)
    return True,'%s checked against a registry, %s by hand; %s of %s entries cited'%(
        c.group(1) if c else '?', mn.group(1) if mn else '?',
        ct.group(1) if ct else '?', ct.group(2) if ct else '?')

def required(out):
    ok='required values missing: none' in out
    return ok,(out.strip().splitlines()[-1] if ok else 'required values missing')

def expects(phrase):
    def judge(out):
        ok=phrase in out
        return ok,(phrase if ok else 'expected "%s"'%phrase)
    return judge

def table1_drift(_=None):
    """Regenerate Table 1 from the statistics and require it to be byte-identical."""
    t=_R+'/ms/table1.tex'; bak=t+'.runall'
    shutil.copy2(t,bak)
    try:
        r=subprocess.run([RF,'tab1/maketab1.py'],capture_output=True,text=True,cwd=HOME)
        if r.returncode!=0: return False,'maketab1 crashed'
        same=filecmp.cmp(bak,t,shallow=False)
    finally:
        shutil.copy2(bak,t); os.remove(bak)
    return same,('byte-identical to the statistics' if same else 'Table 1 has drifted from stats_v25.json')

def without_record(out):
    m=re.search(r'without record (\d+) \| recorded ceiling (\d+)',out)
    if not m: return False,'the scan did not report a count'
    n,c=int(m.group(1)),int(m.group(2))
    if n>c: return False,'%d bold body values have no record, above the recorded ceiling of %d'%(n,c)
    return True,'%d bold body value(s) without a record, ceiling %d'%(n,c)

JOBS=[('audit23  claims, descriptive numbers',  [RF,'audit/audit23.py',CLAIMS], counts),
      ('audit24  claims, row matching and refits',[RF,'audit/audit24.py',CLAIMS], counts),
      ('audit25  claims, inferential numbers',  [RF,'audit/audit25.py',CLAIMS], required),
      ('audit26  supplementary information',    [RF,'audit/audit26.py',SI],     counts),
      ('audit31  body values derived, not stored', [RF,'audit/audit31.py'],         counts),
      ('audit27  manuscript body, orphan values',[RF,'audit/audit27.py'],       body_orphans),
      ('scan     bold body values without a record',[RF,'audit/body_record_scan.py'], without_record),
      ('audit28  reference identifiers',        [RF,'audit/audit28.py']+(['--refresh'] if FULL else []), refs_ident),
      ('table1   drift from the statistics',    None,                            table1_drift),
      ('fig2     Holm family guard',            [SYS,'fig2/fig2.py'],  expects('reproduces stats_v25.json')),
      ('fig3     layer-gap guard',              [SYS,'fig3/fig3.py'],  expects('reproduce stats_v25.json'))]
if FULL:
    JOBS+=[('prep4    representation guard (folds)', [RF,'fig4/prep4.py'],
            expects('twin rates reproduce strictness_v2.json exactly')),
           ('prepS1   supplementary data guard (folds)',[RF,'figS1/prepS1.py'],
            expects('refit60 folds per label')),
           ('audit29  mutation test of audit26',[RF,'audit/audit29.py'],mutation),
           ('audit30  manuscript body, quantities by location',[RF,'audit/audit30.py'],placements)]

# A copy of this work that carries the code and the records but not the manuscript sources,
# which is what the public repository holds until the paper is out, cannot run the checks that
# compare a document with a record. Those are reported as not run, with the reason, rather than
# as failures: a missing input is not a failed check. The distinction holds only when the whole
# manuscript directory is absent; a single file going missing from a complete tree still fails.
DOCS_ABSENT = not os.path.isdir(os.path.join(HOME, 'ms'))
NEEDS_DOCS  = ('audit26', 'audit27', 'audit28', 'audit29', 'audit30', 'audit31', 'scan', 'table1')
if DOCS_ABSENT:
    print('The manuscript sources are not in this copy, so the checks that compare a document')
    print('with a record are reported as not run. Every other check runs as usual.\n')

fails=[]; skipped=[]
for name,cmd,judge in JOBS:
    if DOCS_ABSENT and name.split()[0] in NEEDS_DOCS:
        print('%-44s %s  %s'%(name,'----','not run: it reads the manuscript sources'))
        skipped.append(name); continue
    if cmd is None:
        ok,msg=judge(); out=''
    else:
        cwd=os.path.join(HOME,os.path.dirname(cmd[1])) if cmd[0]==SYS else HOME
        c=list(cmd); 
        if cmd[0]==SYS: c[1]=os.path.basename(cmd[1])
        r=subprocess.run(c,capture_output=True,text=True,cwd=cwd)
        out=(r.stdout or '')+(r.stderr or '')
        ok,msg=(False,'crashed (exit %d)'%r.returncode) if r.returncode else judge(out)
    print('%-44s %s  %s'%(name,'PASS' if ok else 'FAIL',msg))
    if not ok:
        fails.append(name)
        for line in out.strip().splitlines()[-12:]:
            if line.strip(): print('      | '+line)

print()
if fails:
    print('FAILED: '+', '.join(f.split()[0] for f in fails)); sys.exit(1)
if skipped:
    print('%d of %d checks ran; %d were not run because the manuscript sources are not here.'
          % (len(JOBS)-len(skipped), len(JOBS), len(skipped)))
    print('Everything that could run passes.'); sys.exit(0)
print('everything passes'+('' if FULL else '   (run with --full before a deposit or a submission)')); sys.exit(0)
