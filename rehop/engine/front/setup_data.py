from pathlib import Path
import sys,json,os,re,hashlib
from collections import defaultdict,Counter
from strict_root_anchor import StrictRootAnchor
HERE=Path(__file__).resolve().parent
def words(text): return re.findall(r'\w+',text.casefold())
info=json.loads(Path(os.environ['RUN_INPUTS']).read_text())
cases={x['case_id']:x for x in info['cases']}
rec=defaultdict(set);allowed=defaultdict(set);labels=defaultdict(set)
idx=defaultdict(set);names_list=[];pool=[]
for s,p,o,name,prompt,label in info['facts']:
    rec[prompt.format(name)+' '+label].add((s,p,o))
    allowed[s,p].add(o);labels[s,p,o].add(label);names_list.append((name,s))
    pool.append({'requested_rewrite':[{'subject':name}],'orig':{'edit_triples':[(s,p,o)]}})
assert len(rec)==len(allowed)==len(labels)==len(pool)
alias=Path(os.environ['RUN_ALIAS']).read_bytes()
assert hashlib.sha256(alias).hexdigest()=='681c6536a5962cae844501d2932fdd8fcc194fd7b78b22874d677fd9d4e05137'
anchor=StrictRootAnchor(rec,json.loads(alias)['aliases'],names_list)
for name,s in names_list:
    if anchor.resolve(name)==s and words(name):idx[tuple(words(name))].add(s)
rows=[];qs={}
width=max(len(k) for k in idx)
def parse(q):
    t=words(q)
    for length in range(min(width,len(t)),0,-1):
        matches=[(i,idx[tuple(t[i:i+length])]) for i in range(len(t)-length+1) if tuple(t[i:i+length]) in idx]
        if matches:
            if len(matches)!=1 or len(matches[0][1])!=1:return None,' '.join(t)
            i,ids=matches[0]
            return next(iter(ids)),' '.join(t[:i]+['#']+t[i+length:])
    return None,' '.join(t)
