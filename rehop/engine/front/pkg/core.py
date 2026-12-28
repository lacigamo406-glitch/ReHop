import re
from controller import key
raw=r"""1037 director|manager
106 profession|occupation|line of work|field of work
108 employer|employed|employs?|works? (?:at|for)
112 founder|co-founder|founded by|established by|who founded
136 genre|(?:type|style|kind) of music|musical style
140 religio(?:n|us)|faith
1412 language[s]? (?:that .{0,55} )?sp(?:ea|o)k\w*|speaks?
159 headquarters?|headquartered|head office
169 ceo|chief executive(?: officer)?
170 creator|created by|who created
175 performer|artist|singer|performed|sang|sung by|sings
176 manufacturer|company that (?:made|produced)|manufactured by
178 developer|developed by|who developed
19 born|birthplace|place of birth|city of birth
20 died|death|passed away
26 spouse|wife|husband|married|partner
27 citizen(?:ship)?|nationality
286 (?:head )?coach
30 continent
35 head of state
36 capital(?: city)?
364 original language
37 official language
40 child|son|daughter|offspring
407 language .{0,45}written
413 (?:playing )?position
449 broadcaster|broadcasts?
488 chairperson|chairman|chairwoman
495 country of origin|originated|country (?:where|which|that|in which) (?:was )?(?:originally )?(?:developed|created|invented|produced)|country of creation
50 author|writer|written by|wrote
6 head of (?:the )?government
641 sport
69 university|college|educated|school|alma mater
740 (?:where|city .{0,60}) (?:was )?(?:founded|established)
800 (?:(?:well|best)[ -])?(?:famous|known|renowned|noted) for|notable work
937 work location|workplace"""
patterns={'P'+k:re.compile(r'\b(?:'+s+r')\b',re.I) for k,s in (line.split(' ',1) for line in raw.splitlines())}
refs=set('person religion faith ceo company coach head performer singer artist child spouse founder creator author sport position type genre country capital writer partner university employer player daughter son offspring husband wife director developer manufacturer'.split())
def terms(text,root):
    text=re.sub(r'(?<!\w)'+re.escape(root.casefold())+r'(?!\w)',lambda m:' '*len(m[0]),text.casefold())
    for p,pattern in patterns.items():
        for m in pattern.finditer(text):
            if m[0].split()[0] in refs and re.search(r'\b(?:that|this|said|such|aforementioned|previous|identified)\s+(?:\w+\s+)?$',text[:m.start()]) and not re.match(r'(?:of|for)\b',text[m.end():].strip()):continue
            yield p
            break
from itertools import permutations
def decode(v):
    # Each slot reads the variable bound by the previous slot, never an arbitrary entity.
    used=set(); slots=[]
    for step in v['trace']:
        raw=set(terms(step['plan_subquestion'],step['topic_entity'] or ''))
        todo=raw-used
        if not todo and len(raw)==1:todo=raw
        slots.append(sorted(todo))
        if len(todo)==1:used.update(todo)
    return slots

def consistent_input(tr,j):
    return bool(key(tr[j]['topic_entity'])) and (not j or key(tr[j]['topic_entity'])==key(tr[j-1]['answer']))
def source(view,tr,j):
    if j and view.bound_fact(tr[j-1]):
        return view.bound_fact(tr[j-1]).obj
    return view.identify(tr[j]['topic_entity'])

def find_conflict(view,tr,slots):
    for j,t in enumerate(tr):
        if not consistent_input(tr,j) or len(slots[j])!=1 or t['fallback']:continue
        p=slots[j][0]; name=t['topic_entity'];sid=source(view,tr,j)
        pick=view.bound_fact(t)
        # A DEFER answer is associated with evidence only if the full normalized value agrees.
        refs=[pick] if pick else [mem.facts[mem.text[f]] for f in t['retrieved'] if key(mem.facts[mem.text[f]].value)==key(t['answer'])]
        if not refs or len({(z.subject,z.predicate,z.obj) for z in refs})!=1:continue
        z=refs[0]
        assert mem.text[z.statement] not in view.hidden
        same=(z.subject==sid if sid else key(z.name)==key(name))
        future=any(z.predicate in later for later in slots[j+1:])
        if same and z.predicate==p:continue
        # Unknown aliases alone cannot substantiate a subject clash.
        if not same and not sid and z.predicate==p:continue
        why=('future' if future else 'other_predicate') if same else ('wrong_subject' if z.predicate==p else 'both')
        return dict(j=j,reason=why,op=t['phase1']['action'],edge=mem.text[z.statement],expected=p,actual=z.predicate,scope=sid)
    return None

def expansions(view,tr,slots,allowed=None):
    for j,rs in enumerate(slots):
        if not consistent_input(tr,j) or not 3<=len(rs)<=4:continue
        options=[]
        for order in permutations(rs):
            if allowed is not None and not all(allowed[x,y] for x,y in zip(order,order[1:])):continue
            sid=source(view,tr,j); n=0
            for p in order:
                edges=view.lookup(sid,p) if sid else []
                if len(edges)!=1:break
                n+=1;sid=edges[0].obj
            if n>=2:options.append(dict(j=j,order=list(order),support=n))
        if options:return options
    return []
def select(paths):
    n=max((r['support'] for r in paths),default=0)
    best=[r for r in paths if r['support']==n]
    return best[0] if len(best)==1 else None

def run_branch(view,item,start,exp,guard,rd):
    v=item['methods']['v4']; tr=v['trace'];slots=decode(v)
    current=tr[start]['topic_entity'];sid=source(view,tr,start)
    prefix=[t['answer'] for t in tr[:start]]
    seen=set();path=[]
    out=dict(start=start,exp=exp,guard=guard,cost=rd.cost,path=path)
    def close(why):return dict(out,stop=why)
    for j in range(start,len(tr)):
        step=tr[j]
        if exp and j==exp['j']:order=exp['order']
        elif len(slots[j])==1:order=slots[j]
        else:order=[None]
        # No previous suffix values are reused after a changed variable.
        for h,p in enumerate(order):
            ev=dict(j=j,h=h,p=p,name=current,sid=sid)
            marker=(sid or key(current),p or step['plan_subquestion'])
            if marker in seen:return close('cycle')
            seen.add(marker);path.append(ev)
            if p:
                edges=view.lookup(sid,p) if sid else []
                ask=bank[p][1].replace('Alex',current)
                ev.update(q=ask)
                if len(edges)>1:return close('ambiguous')
                if edges:
                    edge=edges[0]
                    idx=mem.text[edge.statement]
                    assert idx not in view.hidden and edge.subject==sid and edge.predicate==p
                    value,obj=edge.value,edge.obj
                    ev.update(src='graph',idx=idx,value=value,obj=obj)
                else:
                    before=rd.calls
                    value=rd(ask,())
                    ev.update(src='plain',value=value)
                    if not key(value):return close('budget' if before==rd.calls else 'refusal')
                    obj=view.identify(value)
            else:
                # If no unique relation is available, keep EAIR's reretrieval on the new prefix.
                ask,facts=rd.checkpoint(j,step['plan_subquestion'],prefix,view)
                if guard and sid:
                    facts=tuple(f for f in facts if mem.facts[mem.text[f]].subject==sid)
                ids=[mem.text[f] for f in facts]
                assert len(ids)<=8 and not view.hidden.intersection(ids)
                before=rd.calls
                value=rd(ask,facts)
                ev.update(src='reader',q=ask,ids=ids,value=value)
                if not key(value):return close('budget' if before==rd.calls else 'refusal')
                obj=view.identify(value)
            if key(value)==key(current) or (obj and obj==sid):return close('self_link')
            current,sid=value,obj
        if j==start and key(current)==key(step['answer']):return close('same_local')
        prefix.append(current)
    return dict(out,stop='complete',result=current)


