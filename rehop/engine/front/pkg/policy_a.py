import re,json
from pathlib import Path
from collections import Counter
import numpy as np
import pair as e,core,gate
from controller import Memory,key
from uniform import Resolver, disambiguate
from core import decode,find_conflict
D=Path(__file__).resolve().parent
def configure(info,alias,bank):
    global mem
    mem=Memory(info['facts'],alias)
    e.views={c['case_id']:mem.view(c['hidden']) for c in info['cases']}
    assert len(e.views)==len(info['cases'])
    core.mem=e.mem=mem
    core.bank=e.bank=bank
    assert e.schema.keys()<=bank.keys()
def execute(a,v,pick,rd):
    if pick is None:return a['v1'],dict(stop='retain',cost=v['cost'],path=[])
    if pick['kind']=='pair':
        def check(k,*_):
            return pick['tail'][str(k)]
        row=e.trial(a,v,rd,selector=lambda *args:pick['order'],
                    resolve=check if 'tail' in pick else None,require_edge=pick.get('require_edge',()))
        return e.policies(row)['outer'],row
    assert pick['kind'] in ('expand','conflict')
    ex={k:x for k,x in pick.items() if k!='kind'} if pick['kind']=='expand' else None
    z=core.run_branch(e.views[a['id']],dict(methods={'v4':v}),pick['j'],ex,not bool(ex),rd)
    return z.get('result',a['v1']),z
def conflict(r,v,question,view,allow_explicit=True):
    if 'order' not in r:return ''
    j=r['frame']['j']
    if j==0:return ''
    prev=v['trace'][j-1]
    edge=view.bound_fact(prev)
    if not edge or e.key(edge.value)!=e.key(r['frame']['name']):return ''
    if edge.predicate not in r['order']:return ''
    # Allow explicit repeated relations, e.g., the spouse of the spouse.
    if allow_explicit and len(list(e.patterns[edge.predicate].finditer(question)))>1:return ''
    return edge.predicate

def parse_order(f,nlp):
    # Only use an explicit, unique anchor. Distance in the dependency tree.
    ss=f['sub'];name=f['name']
    anchors=list(re.finditer(r'(?<!\w)'+re.escape(name)+r'(?!\w)',ss,re.I))
    if len(anchors)!=1:return ()
    doc=nlp(ss)
    m=anchors[0]
    root=doc.char_span(m.start(),m.end(),alignment_mode='expand').root
    def dist(tok):
        a=[root,*root.ancestors]
        b=[tok,*tok.ancestors]
        return min((x+b.index(t) for x,t in enumerate(a) if t in b),default=999)
    d={k:dist(doc.char_span(i,j,alignment_mode='expand').root) for k,(i,j,s) in f['cues'].items()}
    return tuple(sorted(d,key=d.get)) if len(set(d.values()))==2 else ()

def bound_history(view,v,f):
    # Keep a versioned chain of exact bindings ending at the current entity.
    # A missing link invalidates the upstream proof, not the base answer.
    entity=view.identify(f['name'])
    name=e.key(f['name'])
    history=[]
    for n in reversed(range(f['j'])):
        step=v['trace'][n]
        edge=view.bound_fact(step)
        if not edge or e.key(edge.value)!=name or (entity and entity!=edge.obj):break
        if len(view.lookup(edge.subject,edge.predicate))!=1:break
        history.append([n,edge.subject,edge.predicate,edge.obj])
        name,entity=e.key(edge.name),edge.subject
    return history

def decide(a,v,cc,nlp):
    c,i,q=a['id'],a['index'],a['question']
    view=e.views[c]
    s,f=e.proposal(v,a['v1'])
    out=dict(c=c,i=i,status=s)
    if not f:return out
    p,r=f['cues']
    possible=[pair for pair in [(p,r),(r,p)] if cc[pair]]
    prior=max(possible,key=cc.get) if cc[p,r]!=cc[r,p] else ()
    unique=possible[0] if len(possible)==1 else ()
    parsed=parse_order(f,nlp) if not unique else ()
    choice=unique or parsed
    blocked=conflict(dict(frame=f,order=[p,r]),v,q,view,False)
    history=bound_history(view,v,f)
    # Do not consume the only mention of a predicate twice along proven ancestors.
    completed=[pid for n,sub,pid,obj in history if pid in (p,r)
               and len(list(e.patterns[pid].finditer(q)))<=1]
    return dict(**out,prior=prior,unique=unique,syntax=choice,stack=() if completed else choice,
                history=history,completed=completed,blocked=blocked,source='unique' if unique else 'parse' if parsed else 'none',
                count=[cc[p,r],cc[r,p]],frame=f)


def tokens(x):
    return tuple(re.findall(r'[^\W_]+',(x or '').casefold()))
def contains(a,b):
    return bool(b) and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1))
def shortened(name,other):
    x,y=tokens(name),tokens(other)
    return x!=y and (contains(x,y) or contains(y,x))

def enumerate_conflicts(v,view):
    tr=v['trace'];slots=decode(v)
    for j in range(len(tr)):
        b=find_conflict(view,tr,[[]]*j+slots[j:])
        if b and b['j']==j:
            yield b

def inspect(a,v,view,b,slots,signals,counts):
    j=b['j'];tr=v['trace'];step=tr[j];s=signals[j]
    assert s['slot']==slots[j] and len(slots[j])==1
    z=mem.facts[b['edge']]
    assert z.statement in step['retrieved'] and b['edge'] not in view.hidden
    prev=view.bound_fact(tr[j-1]) if j else None
    origin='root' if not j else ('edit' if prev else 'text')
    prior=None
    if j:
        old=signals[j-1]
        prior=prev.predicate if prev else (old['local'] if old['lp']>=.5 else (slots[j-1][0] if len(slots[j-1])==1 else None))
    p=b['expected'];name=step['topic_entity']
    has_id=bool(b['scope'])
    if prev:assert b['scope']==prev.obj
    selected=b['op'] in ('ANSWER','BIND')
    same=b['reason'] in ('future','other_predicate')
    # Only count a reader's matching output as a proxy, never as an observed selection.
    if selected:assert view.bound_fact(step)==z
    seen=p in e.mentions(a['question'],v['state']['initial_entity'])
    fresh=all(p not in slot for slot in slots[:j])
    local=s['local']==p and s['lp']>=.5
    linked=bool(prior and counts[prior,p])
    abbrev=shortened(name,z.name)
    # Shared primitives. The ablation treats the current subject as a bare string/ID.
    if not local:reason='no_local_agreement'
    elif same and not (seen and fresh):reason='predicate_not_grounded'
    elif not same and not has_id:reason='id_unknown'
    else:reason='pass'
    ordinary=reason=='pass'
    if ordinary:
        if origin=='root' and not same and (abbrev or contains(tokens(a['question']),tokens(z.name))):
            reason='full_name_in_question'
        elif origin=='text' and not same and abbrev:
            reason='uncertain_short_name'
        elif origin=='text' and not linked:
            reason='unsupported_transition'
        elif origin=='edit' and not linked and not seen:
            reason='unsupported_transition'
        elif not selected and not same and origin!='edit':
            reason='weak_reader_proxy'
    # An exact ID discontinuity following a bound edit takes precedence over
    # an inferred predicate clash. Ties are resolved by execution order.
    strength=(int(not same and origin=='edit'),int(selected),int(same or linked),-j)
    return dict(**b,prior=prior,origin=origin,explicit=selected,short_name=abbrev,link=linked,
                flat=ordinary,allow=reason=='pass',reason_check=reason,strength=list(strength))


def route(a,v,t,check_link=True,check_root=True,with_source=True,disable=None):
    if t['arms']['source']=='C':return 'C'
    q_roles=e.mentions(a['question'],v['state']['initial_entity'])
    for opt in t['options']:
        if opt['origin']==disable:continue
        if not opt['allow' if with_source else 'flat']:continue
        if opt['origin']=='root':
            # When both predicates are explicit, no executed relation establishes which comes first.
            if check_root and (opt['expected'] not in q_roles or opt['actual'] in q_roles):continue
        elif check_link and not opt['link']:
            # A transition missing from training does not disprove an answer. Abstain from changing it.
            continue
        return str(opt['j'])
    return 'A'


class Coordinator:
    def __init__(self,nlp):
        self.nlp=nlp
        self.counts=Counter({(p,r):n for p,r,n in json.loads((D/'adjacency.json').read_text())})
        assert sum(self.counts.values())==9121
        with np.load(D/'local.npz',allow_pickle=False) as model:
            self.w,self.b,self.ids,self.labels=[model[k] for k in ['w','b','ids','labels']]
            self.lookup={w:i for i,w in enumerate(model['words'])}
        self.local_cache={}
    def predict(self,x):
        if x not in self.local_cache:
            words=re.findall(r'(?u)\b\w\w+\b',x.lower())
            features=words+[a+' '+b for a,b in zip(words,words[1:])]
            counts=Counter(self.lookup[t] for t in features if t in self.lookup)
            v=np.zeros(len(self.ids))
            for i,n in counts.items():v[i]=(1+np.log(n))*self.ids[i]
            z=self.w@(v/(np.linalg.norm(v) or 1))+self.b
            p=np.exp(z-z.max())
            self.local_cache[x]=str(self.labels[z.argmax()]),float(1/p.sum())
        return self.local_cache[x]
    def hints(self,steps,slots):
        return [dict(slot=s,local=name,lp=prob) for t,s in zip(steps,slots,strict=True)
                for name,prob in [self.predict(gate.phrase(t))]]
    def select(self,a,v,online=False,mode="strict"):
        if mode not in ("uniform","strict","guarded"):raise ValueError(mode)
        view=e.views[a['id']]
        tr=v['trace']
        d=decide(a,v,self.counts,self.nlp)
        if d['status'] in ('protected','no_trace'):return None
        pair=d.get('stack_checked') or (d.get('stack') if not d.get('blocked') else None)
        if pair and (not online or d['frame']['j']==len(tr)-1):
            frame=d['frame']
            pick=dict(kind='pair',j=frame['j'],order=list(pair))
            if mode!='strict':
                resolve=Resolver(self,e.bank)
                tail,_=e.suffix(tr,frame['j'],frame['name'],*pair,a['question'],resolve)
                tail=disambiguate(tail,a['question'],frame['name'],e.patterns,resolve.explicit)
                if mode=='guarded' and any(p is None for _,p in tail):return None
                if mode=='guarded':
                    pick['require_edge']=[k for k,p in tail if k not in resolve.explicit]
                pick['tail']={str(k):p for k,p in tail}
            return pick
        slots=decode(v)
        exp=core.select(core.expansions(view,tr,slots,self.counts))
        if exp and (not online or exp['j']==len(tr)-1):
            return dict(kind='expand',**exp)
        opts=[]
        for b in enumerate_conflicts(v,view):
            if online and b['j']!=len(tr)-1:continue
            opts.append(inspect(a,v,view,b,slots,self.hints(tr,slots),self.counts))
        pick=route(a,v,dict(arms={'source':'A'},options=opts))
        if pick!='A':
            return dict(kind='conflict',j=int(pick),order=slots[int(pick)])

