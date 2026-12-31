"""Audit of the Supplementary Information: every number in the notes and in the Supplementary Fig. 1
caption against its generating output, and the two-way correspondence between the items the
manuscript cites and the items the Supplementary Information carries.

Usage: audit26.py [si.tex]   (default <deposit root>/si/si.tex)"""
import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import json, re, collections,re,io,sys,numpy as np,pandas as pd

_pos = [a for a in sys.argv[1:] if not a.startswith('--')]
SI   = _pos[0] if _pos else _R+'/si/si.tex'
# The caption files the SI pulls in, read from the SI itself rather than listed here, so a
# figure added to the Supplementary Information is covered without editing this audit.
CAPS = None  # filled below, once the SI has been read
BODY = [_R+'/ms/methods.tex',_R+'/ms/results.tex',_R+'/ms/abstract.tex',
        _R+'/ms/introduction.tex',_R+'/ms/discussion.tex',
        _R+'/ms/availability.tex',_R+'/fig4/caption_fig4.tex']

si_raw = io.open(SI,encoding='utf-8').read()
CAPS = re.findall(r'\\input\{([^}]*caption_[^}]*)\}', si_raw)
assert CAPS, 'the SI pulls in no caption file; this audit would check none'
cap_raw = ' '.join(io.open(c,encoding='utf-8').read() for c in CAPS)
t = re.sub(r'\s+',' ',si_raw+' '+cap_raw).replace('$','')
t = re.sub(r'\\textbf\{([^}]*)\}',r'\1',t).replace('{,}',',')

P=json.load(open(_R+'/audit/pcmrf_poc60_stats.json'))
R=json.load(open(_R+'/audit/pcmrf_rdkit_stats.json'))
E=json.load(open(_R+'/audit/pcmrf_exact76_stats.json'))
D=json.load(open(_R+'/figS1/figS1_data.json'))
B=json.load(open(_R+'/poc60/build_poc60.json'))
A=json.load(open(_R+'/audit/assign_rows.json'))
F=json.load(open(_R+'/fig4/fig4_data.json'))['pocket 60']

res=[]
# Numeric tokens of the text, comma grouping stripped. Matching on tokens rather
# than on substrings: "23" must not be found inside "27,231".
# Numeric tokens of the text as a multiset. A check matches on the value alone, so a
# value written more than once is found but not located; the count says which is which.
TOK=collections.Counter(m.group(0).replace(',','')
    for m in re.finditer(r'[-+]?\d[\d,]*(?:\.\d+)?',re.sub(r'-{2,}',' ',t)))
# Scoped token counters. A value that two notes both quote (each note restates the main
# arm's difference, and the Holm lists repeat 1.000) is found in the whole document even
# when the occurrence a check is about has been altered. Each check therefore counts only
# inside the section it belongs to: SCOPE['note1'] for the residue-subset refit, 'note2'
# for the exact-rows refit, 'note3' for the open-descriptor refit, 'cap' for the Fig. S1
# caption, and None for the whole document.
def _tok(txt):
    return collections.Counter(m.group(0).replace(',','')
        for m in re.finditer(r'[-+]?\d[\d,]*(?:\.\d+)?',re.sub(r'-{2,}',' ',txt)))
_sec = re.split(r'(?=\\subsection\*\{Supplementary Note )', re.sub(r'\s+',' ',si_raw))
_sec = [re.sub(r'\\textbf\{([^}]*)\}',r'\1',x.replace('$','')).replace('{,}',',') for x in _sec]
SCOPE = {None: TOK, 'cap': _tok(re.sub(r'\\textbf\{([^}]*)\}',r'\1',
                                     re.sub(r'\s+',' ',cap_raw).replace('$','')).replace('{,}',','))}
for _i,_k in enumerate(('note1','note2','note3'),start=1):
    SCOPE[_k] = _tok(_sec[_i]) if _i < len(_sec) else collections.Counter()
NOTE_OF = {'poc60':'note1','exact76':'note2','rdkit':'note3'}

def chk(name,val,fmt,scope=None):
    s=fmt%val; c=SCOPE.get(scope,TOK); n=c[s.replace(',','')]; res.append((name,s,n>0,n))

# A value a section writes more than once stays found when the occurrence a check is about has
# been altered, because chk asks only whether the token is present. Where the prose writes
# several values as one ordered list -- a Holm vector, a set of margins, a count out of a
# total -- the list is matched here as a whole, in order, so each position is held by itself.
RAW = {None: re.sub(r'\s+',' ',si_raw)}
RAW.update({_k: (_sec[_i] if _i < len(_sec) else '')
            for _i,_k in enumerate(('note1','note2','note3'),start=1)})
seqres=[]
def seq(name,vals,fmt,pat,scope=None):
    want=[fmt%v for v in vals]
    m=re.search(pat,RAW.get(scope,RAW[None]))
    got=list(m.groups()) if m else None
    seqres.append((name,want,got))

# ---- design of the three refits ----
chk('poc60 positions',B['n_positions_present'],'%d','note1');  chk('poc60 columns',F['features'],'%d','note1')
chk('poc60 features',F['features']+175,'%d','note1');  chk('main arm features',65+175,'%d','note1')

# ---- the sizes of the two receptor encodings and the two compound blocks ----
# These were named in the prose without being tied to anything. The residue-subset sizes come
# from the two build records, which read them from the code that built the selections; the
# compound-block widths come from the bundles themselves.
C27=json.load(open(_R+'/poc60/build_poc27.json'))
chk('poc27 positions requested',C27['n_positions_requested'],'%d','note1')
chk('poc27 positions present',C27['n_positions_present'],'%d','note1')
chk('poc27 columns',C27['n_columns'],'%d','note1')
chk('poc60 positions requested',B['n_positions_requested'],'%d','note1')
_v3=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
_v2=np.load(_R+'/rebuild/pcmrf_bundle_v2.npz',allow_pickle=True)
chk('authors compound columns',_v3['CFEAT'].shape[1],'%d','note3')
chk('rdkit compound columns',_v2['CFEAT'].shape[1],'%d','note3')
chk('rdkit features in all',65+_v2['CFEAT'].shape[1],'%d','note3')
chk('receptors in the cohort',len(set(_v3['rid'].tolist())),'%d','note2')
chk('poc60 folds',len(pd.read_csv(_R+'/audit/pcmrf_poc60_by_receptor.csv')),'%d','note1')
for k,v in D['tiers'].items(): chk('tier '+k,v,'%d','note2')
chk('anchoring cell rate',A['validation']['cell_rate'],'%.4f','note2')
chk('anchoring column error',100*(1-A['validation']['cell_rate']),'%.1f','note2')

# ---- inferential numbers of the three refits ----
for S,tag in [(P,'poc60'),(R,'rdkit'),(E,'exact76')]:
    sc=NOTE_OF[tag]
    for lab in ['ec50_OFF','ec50_ON']:
        for met in ['AUROC','AP']:
            chk('%s d%s %s'%(tag,met,lab),S[lab+'|'+met]['d'],'%+.4f',sc)
            chk('%s P %s %s'%(tag,met,lab),S[lab+'|'+met]['P'],'%.3f',sc)
            chk('%s q %s %s'%(tag,met,lab),S[lab+'|'+met]['q'],'%.3f',sc)
            chk('%s main d%s %s'%(tag,met,lab),S[lab+'|'+met]['main']['d'],'%+.4f',sc)
for lab in ['ec50_OFF','ec50_ON']:
    for m in ['0.01','0.02','0.05']: chk('poc60 TOST %s %s'%(lab,m),P[lab+'|tost'][m],'%.3f','note1')
    c=P[lab+'|change']
    chk('poc60 change mean '+lab,c['mean'],'%+.4f','note1'); chk('poc60 paired P '+lab,c['paired']['P'],'%.3f','note1')
    chk('exact76 change mean '+lab,E[lab+'|change']['mean'],'%+.4f','note2')
    a=R[lab+'|authors_higher']
    chk('rdkit authors folds '+lab,a['folds'],'%d','note3'); chk('rdkit authors mean '+lab,a['mean'],'%.3f','note3')
mt=P['mtry']
chk('poc60 mtry floor count',mt['poc60_counts'][min(mt['poc60_counts'],key=int)],'%d','note1')
chk('poc27 mtry floor count',mt['poc27_counts'][min(mt['poc27_counts'],key=int)],'%d','note1')
chk('poc60 folds up OFF',P['ec50_OFF|change']['folds_up'],'%d','note1')
chk('poc60 folds down ON',25-P['ec50_ON|change']['folds_up'],'%d','note1')
big=lambda S:min([S[l+'|change'][k] for l in ('ec50_OFF','ec50_ON') for k in ('min','max')],key=lambda v:-abs(v))
chk('poc60 largest change',big(P),'%+.4f','note1'); chk('exact76 largest change',big(E),'%+.4f','note2')

# ---- representation numbers quoted in the caption ----
for rep,short in [('pocket','pocket'),('residue table','residue')]:
    chk(short+' twin by name',np.mean(D['twin'][rep+'|name-matched']['y_off']),'%.3f','cap')
    chk(short+' twin strictest',np.mean(D['twin'][rep+'|exact rows + own sequence']['y_off']),'%.3f','cap')

# ---- receptors and pairs whose pocket vector moves ----
_z=np.load(_R+'/rebuild/pcmrf_bundle_v3.npz',allow_pickle=True)
_ro={int(r):int(i) for r,i in zip(_z['rid'],_z['ridx'])}; _c=sorted(_ro)
_old=_z['RFEAT'][[_ro[c] for c in _c]].astype(float)[:,_z['poc27_sel']]
_new=np.load(_R+'/audit/pocket65_exact76.npy'); _ch=~np.isclose(_old,_new).all(1)
chk('receptors changed',int(_ch.sum()),'%d','note2')
chk('pairs affected',int(np.isin(_z['rid'],np.array(_c)[_ch]).sum()),'%d','note2')
chk('cohort pairs',len(_z['rid']),'%d','note2')

# ---- two-way correspondence of supplementary items ----
cited=set()
for f in BODY:
    for kind,num in re.findall(r'Supplementary\s+(Note|Fig\.)~?\s*(\d+)',io.open(f,encoding='utf-8').read()):
        cited.add(('Fig' if kind.startswith('Fig') else 'Note')+' '+num)
present={'Note '+m for m in re.findall(r'subsection\*\{Supplementary Note (\d+)',si_raw)}
# One registered figure per image the SI includes, numbered in the order they appear.
for _n in range(1, si_raw.count('includegraphics') + 1): present.add('Fig %d' % _n)
orphan=sorted(present-cited); missing=sorted(cited-present)

# ---- the body's restatement of the open-descriptor fold counts ----
# Results repeats two counts that Supplementary Note 3 reports. audit27 matches body
# literals on value alone, so a wrong count there can coincide with an unrelated number
# elsewhere; these two checks tie the body's copy to the generating record instead.
_body = io.open(_R+'/ms/results.tex',encoding='utf-8').read()
_body = re.sub(r'\s*\n\s*',' ',_body)
_m = re.search(r'stronger of the two in (\d+) of 25 folds\s+under \\textsc\{ec50\\_off\}'
               r'\s+and (\d+) of 25 under \\textsc\{ec50\\_on\}', _body)
if _m is None:
    print('ABSENT  body open-descriptor sentence     not found in results.tex')
    res.append(('body rdkit authors folds','sentence',False,0))
else:
    for _lab,_got in (('ec50_OFF',int(_m.group(1))),('ec50_ON',int(_m.group(2)))):
        _want = R[_lab+'|authors_higher']['folds']
        ok = (_got == _want)
        if not ok: print('ABSENT  body rdkit authors folds %-12s body %d, record %d'%(_lab,_got,_want))
        res.append(('body rdkit authors folds '+_lab,'%d'%_got,ok,1))

# ---- first-citation order of supplementary items ----
# Nature-family style numbers supplementary items in order of first citation.
# Document order is abstract, introduction, results, discussion, methods.
DOC_ORDER = [_R+'/ms/abstract.tex',_R+'/ms/introduction.tex',
             _R+'/ms/results.tex',_R+'/ms/discussion.tex',
             _R+'/ms/methods.tex',_R+'/ms/availability.tex']
first = []
for f in DOC_ORDER:
    try: txt = io.open(f,encoding='utf-8').read()
    except OSError: continue
    txt = re.sub(r'\s*\n\s*',' ',txt)
    for m in re.finditer(r'Supplementary\s+(Note|Fig\.)~?\s*(\d+)', txt):
        key = ('Fig' if m.group(1).startswith('Fig') else 'Note') + ' ' + m.group(2)
        if key not in [k for k,_ in first]: first.append((key, f.rsplit('/',1)[-1]))
outoforder = []
for kind in ('Note','Fig'):
    nums = [int(k.split()[1]) for k,_ in first if k.startswith(kind)]
    if nums != sorted(nums):
        outoforder.append((kind, nums))
for kind, nums in outoforder:
    print('OUT OF ORDER  Supplementary %s cited as %s, expected ascending' % (kind, nums))

bad=[r for r in res if not r[2]]
for n,sv,ok,cnt in bad: print('ABSENT  %-34s %s'%(n,sv))
if missing: print('CITED BUT NOT IN THE SI :',missing)
if orphan:  print('IN THE SI BUT NOT CITED :',orphan)
pin=[r for r in res if r[2] and r[3]==1]; many=[r for r in res if r[2] and r[3]>1]
if '--ambiguous' in sys.argv:
    for n,sv,ok,cnt in sorted(many,key=lambda r:-r[3]):
        print('  %-34s %-9s written %d times'%(n,sv,cnt))

# ---- ordered lists, held position by position ----
D = r'(\d+\.\d+)'
QPAT = (r'Holm correction[^.]*?gives q = ' + D + r', ' + D + r', ' + D + r' and ' + D)
for S,tag in [(P,'note1'),(E,'note2'),(R,'note3')]:
    seq('Holm q vector, %s'%tag,
        [S[l+'|'+m]['q'] for l in ('ec50_OFF','ec50_ON') for m in ('AUROC','AP')],
        '%.3f', QPAT, tag)
seq('TOST margins',[0.01,0.02,0.05],'%.2f',
    r'Equivalence at margins ' + D + r', ' + D + r' and ' + D, 'note1')
seq('TOST p vector, ec50_OFF',[P['ec50_OFF|tost'][m] for m in ('0.01','0.02','0.05')],'%.3f',
    r'margins [\d., and]+ gives ' + D + r', ' + D + r' and ' + D + r' under', 'note1')
seq('TOST p vector, ec50_ON',[P['ec50_ON|tost'][m] for m in ('0.01','0.02','0.05')],'%.3f',
    r'ec50._off\} and ' + D + r', ' + D + r' and ' + D, 'note1')
# The null reproduces on every fold of the main arm; the total is the length of that arm's
# per-fold table, and the sentence writes it where another 50 already stands in the note.
seq('null reproduces on every fold',
    [len(pd.read_csv(_R+'/final/pcmrf_main_by_receptor.csv'))],'%d',
    r'reproduces on all (\d+) folds','note1')
seq('mtry floor out of all folds',[mt['poc60_counts'][min(mt['poc60_counts'],key=int)],50],'%d',
    r'smallest value offered in (\d+) of the (\d+) folds','note1')
seq('poc60 folds up, ec50_OFF',[P['ec50_OFF|change']['folds_up'],25],'%d',
    r'higher in (\d+) of (\d+) folds','note1')
seq('poc60 folds down, ec50_ON',[25-P['ec50_ON|change']['folds_up'],25],'%d',
    r'lower in (\d+) of (\d+) folds','note1')
seq('rdkit authors higher, ec50_OFF',[R['ec50_OFF|authors_higher']['folds'],25],'%d',
    r'higher AUROC in (\d+) of (\d+) folds','note3')
seq('rdkit authors higher, ec50_ON',[R['ec50_ON|authors_higher']['folds'],25],'%d',
    r'ec50._off\} and (\d+) of (\d+) under', 'note3')

# A quantity the note states once and then refers back to ("the 137 receptors with no exact
# row") is pinned only at its first statement; a later mention can be altered and the pinned
# one still stands. The number of times each pinned value occurs in its own section is
# therefore recorded, so a changed back-reference shows up as a shifted count. Refresh the
# record deliberately with --occ-refresh after an edit that changes how often a value is
# written, and read the diff before accepting it.
OCC=_R+'/audit/si_occurrence_baseline.json'
occ_now={}
for _n,_v,_ok,_c in res:
    occ_now[_n]='%s|%d'%(_v,_c)
occbad=[]
if '--occ-refresh' in sys.argv:
    json.dump(occ_now,open(OCC,'w'),indent=1,sort_keys=True)
    print('occurrence record refreshed: %d checks'%len(occ_now))
else:
    try: _base=json.load(open(OCC))
    except Exception: _base=None
    if _base is None:
        print('NO OCCURRENCE RECORD: run audit26.py --occ-refresh once to write it'); occbad=['missing']
    else:
        for _k,_v in sorted(occ_now.items()):
            if _k in _base and _base[_k]!=_v:
                bv,bc=_base[_k].rsplit('|',1); nv,nc=_v.rsplit('|',1)
                if bv==nv and bc!=nc:
                    print('OCCURS  %-34s %s written %s time(s), record says %s'%(_k,nv,nc,bc))
                    occbad.append(_k)

seqbad=0
for name,want,got in seqres:
    if got is None:
        print('ABSENT  %-34s the list is not written where expected' % name); seqbad+=1
    elif got!=want:
        print('ORDER   %-34s record %s, prose %s' % (name,','.join(want),','.join(got))); seqbad+=1

print('checked %d | found %d | absent %d | citation mismatches %d | order violations %d | ordered lists %d | list faults %d | occurrence shifts %d | pinned to one place %d | written more than once %d'%(
      len(res),len(res)-len(bad),len(bad),len(missing)+len(orphan),len(outoforder),len(seqres),seqbad,len(occbad),len(pin),len(many)))
print('A check matches on the value alone, so a value written more than once is found but not')
print('located. Run with --ambiguous to see those. The citation check above is independent.')
