from setup_data import *
from graph_direct import edges,direct,slots,vec
from features_cpu import bound_root,encode,text_of,slots as parse_slots,names
import bridge
from resolve import decide
from contextlib import contextmanager
from copy import deepcopy
import spacy
spacy.require_cpu()
nlp=spacy.load(Path(os.environ['RUN_MODELS'])/'en_core_web_sm/en_core_web_sm-3.8.0',exclude=['ner'])
idx0=deepcopy(idx);orig_edges=deepcopy(edges);names0=deepcopy(names)
texts=list(rec)
literal=defaultdict(set)
for s,p,o,name,_,_ in info['facts']:literal[s,p,o].add(tuple(words(name)))
@contextmanager
def visible(cid):
    hidden={texts[i] for i in cases[cid]['hidden']}
    removed={tuple(edge) for t in hidden for edge in rec[t]}
    subjects={s for s,r,o in removed}
    restore=set()
    try:
        direct.cache_clear()
        for s in subjects:
            edges[s]=[(r,o) for r,o in orig_edges.get(s,[]) if (s,r,o) not in removed]
            names[s]={name for r,o in edges[s] for name in literal[s,r,o]}
            for key in names0[s]-names[s]:
                if key in idx and s in idx[key]:
                    idx[key].remove(s);restore.add(key)
                    if not idx[key]:del idx[key]
        yield hidden,removed
    finally:
        for s in subjects:
            if s in orig_edges:edges[s]=orig_edges[s].copy()
            else:edges.pop(s,None)
            names[s]=names0[s].copy()
        for key in restore:idx[key]=idx0[key].copy()
        direct.cache_clear()
def run(batch):
    forms=set();required=set()
    for c in batch:
        cid=c['case_id']
        assert cases[cid]['questions']==[q['question'] for q in c['questions']]
        with visible(cid) as (hidden,removed):
            for q in c['questions']:
                m=q['methods']['v4']
                assert all(not hidden.intersection(z['retrieved']) for z in m['trace'])
                if m['failure']:continue
                assert len(m['trace'])==len(m['state']['plan'])>0
                s,t=parse(q['question'])
                if s:forms.add(t)
                b=bound_root(q)
                if b:forms.add(b[-1])
                required.update(z['plan_subquestion'] for z in m['trace'])
    extra=sorted(forms-set(slots))
    for t,doc in zip(extra,nlp.pipe(map(text_of,extra)),strict=True):
        slots[t]=parse_slots(doc)
        required.update(x[a] for x in slots[t] for a in ['phrase','lemma'])
    add=sorted(required-set(vec))
    if add:vec.update(dict(zip(add,encode(add),strict=True)))
    results=[]
    for c in batch:
        cid=c['case_id']
        with visible(cid) as (hidden,removed):
            for i,q in enumerate(c['questions']):
                m=q['methods']['v4'];key=(cid,i)
                if m['failure']:
                    results.append(dict(id=cid,i=i+1,base=None,final=None,failure=m['failure']))
                    continue
                s,t=parse(q['question']);qs[key]=(s,t)
                old=direct(s,t);d=decide(old,s,t,m)
                bridge.extra['roots'][key]=bound_root(q);bridge.prior[key]=d
                b=bridge.repair(key,m)
                for path in [old,d['dynamic'],b]:
                    for subj,p,o,v in path.get('walk',[]):
                        assert (subj,p,o) not in removed and (p,o) in edges[subj] and labels[subj,p,o]=={v}
                results.append(dict(id=cid,i=i+1,start=s,base=d['outputs']['both'],final=b.get('answer',d['outputs']['both']),source=d['route']['both'],repair=b,original=old,dynamic=d['dynamic']))
    assert len(results)==3*len(batch) and idx==idx0 and edges==orig_edges and names==names0
    return results
