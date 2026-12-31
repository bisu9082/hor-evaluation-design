import os as _os
_R = _os.environ.get('DEPOSIT_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PY = _os.environ.get('PINNED_PYTHON', 'python3')  # the scikit-learn 1.5.2 interpreter
import re,io,subprocess,collections
RF=_PY
FILES=[_R+'/ms/abstract.tex',_R+'/ms/introduction.tex',_R+'/ms/results.tex',
       _R+'/ms/discussion.tex',_R+'/ms/methods.tex',_R+'/ms/availability.tex']+\
      [_R+'/fig%d/caption_fig%d.tex'%(i,i) for i in (1,2,3,4,5)]
def verdict():
    o=subprocess.run([RF,_R+'/audit/audit27.py'],capture_output=True,text=True).stdout
    m=re.search(r'absent (\d+)',o); return int(m.group(1)) if m else -1
def bump(v):
    if '.' in v:
        h,t=v.rsplit('.',1); return h+'.'+t[:-1]+str((int(t[-1])+5)%10)
    s=v.replace(',',''); out=s[:-1]+str((int(s[-1])+5)%10)
    return out if ',' not in v else format(int(out),',')
tot=0; missed=collections.Counter(); ex={}
for f in FILES:
    orig=io.open(f,encoding='utf-8').read()
    spans=[(m.start(1),m.end(1),m.group(1)) for m in
           re.finditer(r'(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])',re.sub(r'-{2,}','  ',orig))]
    try:
        for a,b,v in spans:
            nv=bump(v)
            if nv==v: continue
            tot+=1
            io.open(f,'w',encoding='utf-8').write(orig[:a]+nv+orig[b:])
            if verdict()==0:
                k=f.rsplit('/',1)[-1]; missed[k]+=1
                ex.setdefault((k,v),re.sub(r'\s+',' ',orig[max(0,a-50):b+18]))
    finally:
        io.open(f,'w',encoding='utf-8').write(orig)
print("본문 검사 위치 %d | 미검출 %d (%.0f%%)\n"%(tot,sum(missed.values()),100*sum(missed.values())/tot))
for k,c in missed.most_common(): print("  %-22s %d"%(k,c))
print("\n예시:")
for (k,v),c in list(ex.items())[:10]: print("  %-18s %-8s ...%s..."%(k,v,c))
