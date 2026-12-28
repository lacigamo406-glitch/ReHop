"""Operates on unlabelled questions, retrieved edges and existing model outputs only."""
from collections import defaultdict, Counter
from functools import lru_cache
import json
from dataclasses import dataclass
import numpy as np
from nltk.stem.snowball import EnglishStemmer
from graph_direct import HERE, slots, bank, vec, relations, ri, M, offset, edges, labels, words, qs, rows

stem=lru_cache(None)(EnglishStemmer().stem)
lexicon=defaultdict(set)
for rel,descriptions in bank.items():
    for desc in descriptions:
        for w in words(desc):
            lexicon[stem(w)].add(rel)
# A phrase from a question or cloze alone is not a declaration of the relation's range.
# Only use a shared head as a constraint when it occurs in multiple relation names.
families=defaultdict(set)
for rel,descriptions in bank.items():
    for desc in descriptions:
        if 'Alex' not in desc:
            for w in words(desc):families[stem(w)].add(rel)
# Type nouns and light predicates are not separate required hops.
generic=set('person individual company organization city country name home place role thing identify determine find locate contain associate known work type current language field university team position'.split())

@lru_cache(None)
def goals(template):
    items=slots[template]
    if not items:return {}
    V=np.stack([vec[x[k]] for x in items for k in ('phrase','lemma')])
    sim=np.maximum.reduceat(V@M.T,offset,axis=1).reshape(len(items),2,len(ri)).max(axis=1)
    z=(sim-sim.mean(axis=1,keepdims=True))/np.maximum(sim.std(axis=1,keepdims=True),1e-6)
    groups=defaultdict(list)
    for x,values in zip(items,z):
        if x['lemma'] in generic or x['token'] in generic:continue
        ids=np.argsort(-values)
        lexical=lexicon.get(stem(x['token']),set())|lexicon.get(stem(x['lemma']),set())
        if len(lexical)==1:
            rel=next(iter(lexical))
            source='lexical'
        elif values[ids[0]]>=2.5 and values[ids[0]]-values[ids[1]]>=.5:
            rel=relations[ids[0]]
            source='semantic'
        else:continue
        groups[rel].append((x['distance'],x['token'],x['lemma'],source,round(float(values[ri[rel]]),4)))
    # Collapse light verbs whose direct object already resolves to a unique relation.
    # Example: "holds citizenship" is one request, not two.
    objects={x['head'] for x in items if x['dep'] in ('dobj','obj') and len(lexicon.get(stem(x['token']),()))==1}
    out={}
    for rel,mentions in groups.items():
        keep=[cue for cue in mentions if not (cue[3]=='semantic' and cue[2] in objects)]
        if keep:out[rel]=keep
    return out

def terminal_family(t):
    # A requested answer noun shared by multiple schema entries constrains the endpoint,
    # without forcing a single sense or inferring a missing fact.
    tokens=t.split()
    for j,w in enumerate(tokens[:3]):
        if w in ('what','which') and j+1<len(tokens):
            noun=tokens[j+1]
            if noun in ('is','was','are','were','do','did','does','has','name','kind','type','original','current'):
                return set()
            family=families.get(stem(noun),set())
            if len(family)>1:return family
    return set()

@dataclass(frozen=True)
class State:
    entity:str
    pending:frozenset
    bound:tuple

def consume(st,rel,o,label):
    assert rel in st.pending
    return State(o,st.pending-{rel},st.bound+((st.entity,rel,o,label),))

def solve(s,g):
    if not s:return dict(status='no_root',visits=0)
    if not 2<=len(g)<=4:return dict(status='goal_count',visits=0)
    found=[];count=0;dead=0
    def step(st):
        nonlocal count,dead
        if not st.pending:
            found.append(st.bound);return
        opts=[]
        for p,o in edges.get(st.entity,[]):
            count+=1
            if p in st.pending:
                opts.append((min(y[0] for y in g[p]),p,o))
        if not opts:dead+=1
        for _,p,o in sorted(opts):
            label=next(iter(labels[st.entity,p,o]))
            step(consume(st,p,o,label))
    step(State(s,frozenset(g),tuple()))
    res=dict(visits=count,dead_ends=dead,complete_paths=len(found))
    if len(found)!=1:return dict(status='incomplete' if not found else 'ambiguous',**res)
    chain=found[0];p=[e[1] for e in chain]
    return dict(status='complete',path=p,walk=chain,answer=chain[-1][-1],
                pending=[sorted(set(g)-set(p[:j])) for j in range(len(p)+1)],**res)

def norm(x):return ' '.join(words(x or ''))

def coverage(candidate,goal,trace):
    # One V4 step can discharge at most one goal. Credit an actual match even if the planned relation was implicit.
    path=candidate['path']
    if set(path)!=set(goal) or len(path)!=len(goal):return dict(accept=False,why='not_exact_cover')
    cues={p:{stem(w) for x in goal[p] for w in x[1:3]} for p in path}
    planned=[];actual=[]
    for st in trace:
        terms={stem(w) for w in words(st['plan_subquestion'])}
        planned.append([p for p in path if terms & cues[p] or any(lexicon.get(w)=={p} for w in terms)])
        actual.append([p for p,edge in zip(path,candidate['walk']) if norm(edge[3])==norm(st['answer'])])
    n=len(path);matched=[0]*(n+1)
    for intent,done in zip(planned,actual):
        prev=matched.copy()
        for k,p in enumerate(path,1):
            matched[k]=max(prev[k],matched[k-1],prev[k-1]+int(p in intent or p in done))
    seen={p for step in actual for p in step}
    merged=any(len(step)>=2 and any(p not in seen for p in step) for step in planned)
    gap=matched[n]<n
    accept=gap and merged and len(seen)<n
    return dict(accept=accept,planned=planned,actual=actual,neural_coverage=matched[n],symbolic_coverage=n,
                merged=merged,why='unresolved_merge' if accept else 'no_verified_gap')

def decide(old,s,t,m):
    n=len(m['state']['plan'])
    assert n==len(m['trace'])
    active=old['status']=='complete' and old['top_end']==old['path'][-1]
    original=active and len(old['path'])>n
    g=goals(t) if s else {}
    new=solve(s,g)
    family=terminal_family(t)
    complete=new['status']=='complete' and (not family or new['path'][-1] in family)
    same_target=active and (not family or old['path'][-1] in family)
    cold=coverage(old,g,m['trace']) if same_target else dict(accept=False)
    cnew=coverage(new,g,m['trace']) if complete else dict(accept=False)
    def route(d,c):
        if original:return 'original'
        if d and complete and len(new['path'])>n:return 'dynamic'
        if c and cold['accept']:return 'coverage'
        if d and c and cnew['accept']:return 'dynamic_coverage'
        return 'v4'
    paths={name:route(d,c) for name,d,c in [('base',0,0),('dynamic',1,0),('coverage',0,1),('both',1,1)]}
    outputs={name:m['answer'] if how=='v4' else new['answer'] if how.startswith('dynamic') else old['answer'] for name,how in paths.items()}
    return dict(root=s,goals=g,terminal_family=sorted(family),dynamic=new,old_cover=cold,new_cover=cnew,route=paths,outputs=outputs)

