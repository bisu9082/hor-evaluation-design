import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
#!/usr/bin/env python3
"""audit28: every reference carries a resolvable identifier, and the bibliography
agrees with what the registry says.

DOI       -> Crossref, then DataCite. Year, first-author family name and title
             are compared; volume and pages too when the entry gives them.
arXiv     -> the arXiv API. Title is compared.
JSTOR,
OpenReview-> the identifier is resolved over the network. These registries do not
             serve comparable metadata, so the entry must also appear in
             audit/refs_manual.json saying how its fields were confirmed by hand.
no id     -> failure.

Two entries carrying the same identifier are a failure: the same work has been
filed twice under different keys, and the bibliography would list it twice.

It also checks the bibliography against the manuscript both ways: an entry that
nothing cites is a failure, and so is a citation with no entry. LaTeX warns about
the second; nothing warns about the first.

Responses are cached in audit/refs_registry_cache.json. Without --refresh the
cache is used and a missing entry is a failure, so the fast path stays offline.
"""
import json, re, io, sys, os, time, glob, unicodedata, urllib.request, urllib.parse

HERE=os.path.dirname(os.path.abspath(__file__))
BIB=sys.argv[1] if len(sys.argv)>1 and not sys.argv[1].startswith('--') else _R+'/ms/refs.bib'
CACHE=os.path.join(HERE,'refs_registry_cache.json')
MANUAL=os.path.join(HERE,'refs_manual.json')
PROV=os.path.join(HERE,'model_provenance.json')
REFRESH='--refresh' in sys.argv
UA='reference-identifier-audit/1.0'

# LaTeX spells accented and non-ASCII letters several ways, and a registry serves
# them as Unicode. Both sides are folded to plain ASCII letters before comparing,
# so Billesb{\o}lle and Billesboelle both come out as billesbolle.
LETTER={'o':'o','O':'O','ae':'ae','AE':'AE','oe':'oe','OE':'OE','ss':'ss',
        'l':'l','L':'L','aa':'a','AA':'A','dh':'d','DH':'D','th':'th','TH':'TH',
        'i':'i','j':'j'}
FOLD={'\u00f8':'o','\u00e6':'ae','\u0153':'oe','\u00df':'ss','\u0142':'l',
      '\u0111':'d','\u00f0':'d','\u00fe':'th','\u0131':'i'}
ACCENT=r'["\'`^~=.vcuHrbdt]'

def norm(t):
    t=t or ''
    # an accent command applied to a letter, with or without braces
    t=re.sub(r'\\'+ACCENT+r'\s*\{?([a-zA-Z])\}?', r'\1', t)
    # a control word that is itself a letter, such as \o or \ae
    t=re.sub(r'\\([a-zA-Z]{1,2})(?![a-zA-Z])',
             lambda m: LETTER.get(m.group(1), ' '), t)
    t=re.sub(r'\\[a-zA-Z]+', ' ', t)
    t=re.sub(r'[{}$\\]', '', t)
    t=unicodedata.normalize('NFKD', t)
    t=''.join(FOLD.get(c, c) for c in t)
    t=''.join(c for c in t if not unicodedata.combining(c))
    return [w for w in re.split(r'[^0-9a-z]+', t.lower()) if w]

def overlap(a,b):
    A,B=set(norm(a)),set(norm(b))
    return len(A&B)/max(1,len(A|B))

class Absent(Exception):
    """The registry answered, and it has no such record."""

class RateLimited(Exception):
    """The registry kept asking us to wait. This says nothing about the record."""

def get(url, tries=6):
    """A 404 means absent and is final. A 429 or 5xx is the registry asking us to
    wait, not an answer about the record, so it is retried before giving up."""
    last=None
    for i in range(tries):
        req=urllib.request.Request(url,headers={'User-Agent':UA})
        try:
            with urllib.request.urlopen(req,timeout=30) as r:
                return r.status, r.read().decode('utf-8','replace')
        except urllib.error.HTTPError as e:
            if e.code==404: raise Absent('404 %s'%url)
            if e.code in (429,500,502,503,504):
                last=e
                wait=e.headers.get('Retry-After') if e.headers else None
                try: wait=float(wait)
                except (TypeError,ValueError): wait=3*(i+1)
                time.sleep(min(wait,20)); continue
            raise
        except Exception as e:
            last=e; time.sleep(2*(i+1))
    if isinstance(last,urllib.error.HTTPError) and last.code==429:
        raise RateLimited('rate limited after %d tries: %s'%(tries,url))
    raise last

def parse_bib(path):
    s=io.open(path,encoding='utf-8').read()
    out=[]
    for m in re.finditer(r'@(\w+)\{([^,]+),(.*?)\n\}', s, re.S):
        body=m.group(3); f={}
        for fm in re.finditer(r'(\w+)\s*=\s*\{(.*?)\}\s*(?:,|$)', body, re.S):
            f[fm.group(1).strip().lower()]=' '.join(fm.group(2).split())
        out.append((m.group(2).strip(), m.group(1).lower(), f))
    return out

def ident(f):
    if f.get('doi'): return ('doi', f['doi'])
    n=f.get('note','')
    a=re.search(r'arXiv:\s*([0-9.]+(?:v\d+)?)', n, re.I)
    if a: return ('arxiv', a.group(1))
    j=re.search(r'JSTOR\s+(\d+)', n, re.I)
    if j: return ('jstor', j.group(1))
    u=f.get('url','')
    o=re.search(r'openreview\.net/forum\?id=([\w-]+)', u)
    if o: return ('openreview', o.group(1))
    return ('none', '')

def cited_keys():
    """Every key cited in the manuscript, the supplementary information and the
    figure captions. Files ending in test.tex are build wrappers, not content."""
    out=set(); seen=[]
    for pat in (_R+'/ms/*.tex',_R+'/si/*.tex',_R+'/fig*/caption*.tex'):
        for f in sorted(glob.glob(pat)):
            if f.endswith('test.tex'): continue
            seen.append(f)
            for m in re.findall(r'\\cite\{([^}]*)\}', io.open(f,encoding='utf-8',errors='replace').read()):
                out |= {k.strip() for k in m.split(',') if k.strip()}
    return out, seen

cache=json.load(io.open(CACHE,encoding='utf-8')) if os.path.exists(CACHE) else {}
manual=json.load(io.open(MANUAL,encoding='utf-8')) if os.path.exists(MANUAL) else {}
res=[]

STALE=[]
def fetch(kind,val):
    key='%s:%s'%(kind,val)
    if key in cache and not REFRESH: return cache[key]
    prev=cache.get(key)
    rec={'fetched':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    try:
        if kind=='doi':
            try:
                st,b=get('https://api.crossref.org/works/'+urllib.parse.quote(val))
                d=json.loads(b)['message']; rec['registry']='crossref'
                rec['title']=(d.get('title') or [''])[0]
                yrs=set()
                for kk in ('issued','published-print','published-online','published'):
                    dp=(d.get(kk) or {}).get('date-parts') or []
                    if dp and dp[0] and dp[0][0]: yrs.add(dp[0][0])
                rec['year']=(d.get('issued',{}).get('date-parts') or [[None]])[0][0]
                rec['years']=sorted(yrs)
                au=d.get('author') or [{}]
                rec['family']=au[0].get('family','')
                rec['volume']=d.get('volume'); rec['page']=d.get('page')
                rec['container']=(d.get('container-title') or [''])[0]
            except Absent:
                st,b=get('https://api.datacite.org/dois/'+urllib.parse.quote(val))
                d=json.loads(b)['data']['attributes']; rec['registry']='datacite'
                ts=d.get('titles') or [{}]
                rec['title']=ts[0].get('title','')
                rec['year']=d.get('publicationYear')
                cr=d.get('creators') or [{}]
                rec['family']=cr[0].get('familyName') or cr[0].get('name','')
                rec['volume']=None; rec['page']=None; rec['container']=d.get('publisher')
        elif kind=='arxiv':
            st,b=get('https://export.arxiv.org/api/query?id_list='+urllib.parse.quote(val))
            t=re.search(r'<entry>.*?<title>(.*?)</title>', b, re.S)
            rec['registry']='arxiv'; rec['title']=' '.join(t.group(1).split()) if t else ''
            rec['year']=None; rec['family']=''; rec['volume']=None; rec['page']=None; rec['container']='arXiv'
        elif kind=='jstor':
            st,_=get('https://www.jstor.org/stable/'+val)
            rec['registry']='jstor'; rec['resolved']=(st==200)
        elif kind=='openreview':
            st,_=get('https://openreview.net/forum?id='+val)
            rec['registry']='openreview'; rec['resolved']=(st==200)
        rec['ok']=True
    except RateLimited as e:
        if prev and prev.get('ok'):
            STALE.append(key)
            return prev
        rec['ok']=False; rec['ratelimited']=True; rec['error']=str(e)
    except Exception as e:
        rec['ok']=False; rec['error']='%s: %s'%(type(e).__name__,e)
    cache[key]=rec
    return rec

for key,typ,f in parse_bib(BIB):
    kind,val=ident(f)
    if kind=='none':
        res.append((key,'NO IDENTIFIER','')); continue
    if kind in ('jstor','openreview') and key not in manual:
        res.append((key,'FAIL','%s %s is not recorded in refs_manual.json'%(kind,val))); continue
    if (('%s:%s'%(kind,val)) not in cache) and not REFRESH:
        res.append((key,'FAIL','%s %s not in the cache; run with --refresh'%(kind,val))); continue
    r=fetch(kind,val)
    if REFRESH: time.sleep(1.0)
    if not r.get('ok'):
        if r.get('ratelimited'):
            res.append((key,'FAIL','%s %s: the registry rate-limited us, so this entry was not checked; rerun --refresh'%(kind,val)))
        else:
            res.append((key,'FAIL','%s %s did not resolve (%s)'%(kind,val,r.get('error'))))
        cache.pop('%s:%s'%(kind,val),None)
        continue
    if kind in ('jstor','openreview'):
        res.append((key,'OK-MANUAL' if r.get('resolved') else 'FAIL',
                    '%s %s %s'%(kind,val,'resolves; fields confirmed by hand' if r.get('resolved') else 'did not resolve')))
        continue
    bad=[]
    ov=overlap(f.get('title',''), r.get('title',''))
    thr=0.4 if typ=='misc' else 0.6
    if ov<thr: bad.append('title overlap %.2f vs registry "%s"'%(ov,(r.get('title') or '')[:55]))
    yrs=[str(y) for y in (r.get('years') or ([r['year']] if r.get('year') else []))]
    if yrs and f.get('year') and str(f['year']) not in yrs:
        bad.append('year %s vs registry %s'%(f['year'],'/'.join(yrs)))
    if r.get('family') and f.get('author'):
        fam=re.split(r'[,\s]',re.sub(r'[{}\\]','',f['author'].split(' and ')[0]))[0]
        if fam and norm(fam) and norm(r['family']) and norm(fam)[0] not in norm(r['family']):
            bad.append('first author %s vs registry %s'%(fam,r['family']))
    if r.get('volume') and f.get('volume') and str(r['volume'])!=str(f['volume']):
        bad.append('volume %s vs registry %s'%(f['volume'],r['volume']))
    if r.get('page') and f.get('pages') and norm(f['pages'])!=norm(r['page']):
        bad.append('pages %s vs registry %s'%(f['pages'],r['page']))
    res.append((key,'OK' if not bad else 'FAIL','; '.join(bad) or '%s %s'%(r['registry'],val)))

seen_id={}
for key,typ,f in parse_bib(BIB):
    kind,val=ident(f)
    if kind=='none': continue
    sig=(kind,val.strip().lower())
    seen_id.setdefault(sig,[]).append(key)
for sig,ks in sorted(seen_id.items()):
    if len(ks)>1:
        res.append((','.join(ks),'FAIL','share the identifier %s %s'%(sig[0],sig[1])))

entry_keys={k for k,_,_ in parse_bib(BIB)}
prov=json.load(io.open(PROV,encoding='utf-8')) if os.path.exists(PROV) else None
nmodel=0
if prov is None:
    res.append(('model_provenance','FAIL','audit/model_provenance.json is missing'))
else:
    for m in prov.get('models',[]):
        nmodel+=1
        bk=m.get('bibkey')
        if bk not in entry_keys:
            res.append((m.get('name_in_manuscript','?'),'FAIL',
                        'model provenance names bibkey %s, which is not in refs.bib'%bk))
cited, scanned = cited_keys()
for k in sorted(entry_keys - cited):
    res.append((k,'NEVER CITED','in refs.bib but cited nowhere in the manuscript'))
for k in sorted(cited - entry_keys):
    res.append((k,'FAIL','cited in the manuscript but absent from refs.bib'))

json.dump(cache, io.open(CACHE,'w',encoding='utf-8'), indent=1, sort_keys=True)
fails=[r for r in res if r[1] in ('FAIL','NO IDENTIFIER','NEVER CITED')]
for k,st,d in res:
    if st in ('FAIL','NO IDENTIFIER','NEVER CITED'): print('%-14s %-14s %s'%(k,st,d))
ok=len([r for r in res if r[1]=='OK']); man=len([r for r in res if r[1]=='OK-MANUAL'])
print('entries %d | registry-checked %d | manually confirmed %d | cited %d of %d | source files %d | failures %d'%(
      len(entry_keys),ok,man,len(entry_keys & cited),len(entry_keys),len(scanned),len(fails)))
if STALE:
    print('%d entries could not be re-queried because the registry rate-limited us; each'%len(STALE))
    print('was checked against the registry on an earlier run and that record was used.')
print('%d published models are recorded in model_provenance.json with the entry that cites'%nmodel)
print('each. Whether a correspondence is true is not machine-checkable; only its presence is.')
print('Manually confirmed entries carry an identifier that resolves but a registry that')
print('serves no comparable metadata; audit/refs_manual.json records how each was checked.')
sys.exit(1 if fails else 0)
