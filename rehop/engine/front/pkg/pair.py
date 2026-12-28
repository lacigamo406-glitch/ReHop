import re
from controller import key
schema={
'P1037':r'director|manager',
'P106':r'profession|occupation|line of work|field of work',
'P108':r'employer|employed|employs?|works? (?:at|for)',
'P112':r'founder|co-founder|founded by|established by|who founded',
'P136':r'genre|(?:type|style|kind) of music|musical style',
'P140':r'religio(?:n|us)|faith',
'P1412':r'language[s]? (?:that .{0,55} )?sp(?:ea|o)k\w*|speaks?',
'P159':r'headquarters?|headquartered|head office',
'P169':r'ceo|chief executive(?: officer)?',
'P170':r'creator|created by|who created',
'P175':r'performer|artist|singer|performed|sang|sung by|sings',
'P176':r'manufacturer|company that (?:made|produced)|manufactured by',
'P178':r'developer|developed by|who developed',
'P19':r'born|birthplace|place of birth|city of birth',
'P20':r'died|death|passed away',
'P26':r'spouse|wife|husband|married|partner',
'P27':r'citizen(?:ship)?|nationality',
'P286':r'(?:head )?coach',
'P30':r'continent',
'P35':r'head of state',
'P36':r'capital(?: city)?',
'P364':r'original language',
'P37':r'official language',
'P40':r'child|son|daughter|offspring',
'P407':r'language .{0,45}written',
'P413':r'(?:playing )?position',
'P449':r'broadcaster|broadcasts?',
'P488':r'chairperson|chairman|chairwoman',
'P495':r'country of origin|originated|country (?:where|which|that|in which) (?:was )?(?:originally )?(?:developed|created|invented|produced)|country of creation',
'P50':r'author|writer|written by|wrote',
'P6':r'head of (?:the )?government',
'P641':r'sport',
'P69':r'university|college|educated|school|alma mater',
'P740':r'(?:where|city .{0,60}) (?:was )?(?:founded|established)',
'P800':r'(?:(?:well|best)[ -])?(?:famous|known|renowned|noted) for|notable work',
'P937':r'work location|workplace'
}
patterns={p:re.compile(r'\b(?:'+s+r')\b',re.I) for p,s in schema.items()}
def mentions(t,name):
    s=t.casefold()
    if name:
        s=re.sub(r'(?<!\w)'+re.escape(name.casefold())+r'(?!\w)',lambda m:' '*len(m[0]),s)
    found={}
    for p,pattern in patterns.items():
        for m in pattern.finditer(s):
            if re.search(r'\b(?:that|this|said|such|aforementioned|previous|identified)\s+(?:\w+\s+)?$',s[:m.start()]) and m[0].split()[0] in ('person','religion','faith','ceo','company','coach','head','performer','singer','artist','child','spouse','founder','creator','author','sport','position','type','genre','country','capital','writer','partner','university','employer','player','child','daughter','son','offspring','husband','wife','director','developer','manufacturer'):
                if not re.match(r'(?:of|for)\b',s[m.end():].strip()):
                    continue
            found[p]=[m.start(),m.end(),t[m.start():m.end()]]
            break
    return found

def proposal(v,prior):
    if v.get('failure') or not v['trace']:return 'no_trace',None
    if key(prior)!=key(v['answer']):return 'protected',None
    for j,t in enumerate(v['trace']):
        name=t['topic_entity']
        if not name or (j and key(name)!=key(v['trace'][j-1]['answer'])):continue
        cues=mentions(t['plan_subquestion'],name)
        if j:
            prev=v['trace'][j-1]
            used=mentions(prev['plan_subquestion'],prev['topic_entity'])
            if len(used)==1:
                cues={p:z for p,z in cues.items() if p not in used}
        if len(cues)==2:
            return 'candidate',dict(j=j,name=name,sub=t['plan_subquestion'],cues=cues)
    return 'no_pair',None


def atomic(view,name,sid,p,reader,log,stage):
    q=bank[p][1].replace('Alex',name)
    event=dict(stage=stage,name=name,sid=sid,p=p,q=q)
    log.append(event)
    edges=view.lookup(sid,p) if sid else []
    if len(edges)>1:return None,None,'ambiguous'
    if edges:
        e=edges[0]
        i=view.pool.text[e.statement]
        assert i not in view.hidden
        event.update(src='edit',edge=i,value=e.value,obj=e.obj)
        return e.value,e.obj,None
    before=reader.calls
    value=reader(q,())
    event.update(src='plain',value=value)
    if not key(value):return None,None,'budget' if before==reader.calls else 'refusal'
    return value,view.identify(value),None

def suffix(tr,j,root,inner,outer,q,resolve=None):
    plan=[]
    overlap=False
    original=set(mentions(q,root))
    for k in range(j+1,len(tr)):
        sub=tr[k]['plan_subquestion']
        cut=mentions(sub,root)
        if k==j+1 and key(root) in key(sub) and set(cut)=={inner}:
            overlap=True
            continue
        pending=set(cut)-{inner,outer}
        if resolve is None:
            pred=next(iter(pending)) if len(pending)==1 and pending <= original else None
        else:
            pred=resolve(k,tr[k], q, root, pending, original, {inner,outer})
        plan.append((k,pred))
    return plan,overlap

def trial(a,v,reader,selector,resolve=None,require_edge=()):
    cid,i,q=a['id'],a['index'],a['question']
    view=views[cid]
    tr=v['trace']
    stop,f=proposal(v,a['v1'])
    path=[]
    record=dict(c=cid,i=i,base=a['v1'],frame=f,cost=reader.cost,path=path)
    def end(reason,**info):
        return dict(record,stop=reason,**info)
    if not f:return end(stop)
    j=f['j']
    order=selector(f,q,tr,reader)
    if order is None:return end('budget')
    if not order:return end('reject_split')
    inner,outer=order
    suffix_plan,overlap=suffix(tr,j,f['name'],inner,outer,q,resolve)
    record.update(order=order,tail=suffix_plan,removed_duplicate=overlap)
    current=f['name']
    sid=view.identify(current)
    if j:
        edge=view.bound_fact(tr[j-1])
        if edge:sid=edge.obj
    prefix=[t['answer'] for t in tr[:j]]
    # Resolve the bridge first. Only the resulting object ID may open the suspended goal.
    stack=[('tail',k,p) for k,p in reversed(suffix_plan)]+[('outer',j,outer),('inner',j,inner)]
    seen=set()
    while stack:
        stage,k,p=stack.pop()
        marker=(sid or key(current),p or tr[k]['plan_subquestion'])
        if marker in seen:return end('cycle')
        seen.add(marker)
        if p:
            if stage=='tail' and k in require_edge and (not sid or len(view.lookup(sid,p))!=1):
                return end('unconfirmed_relation')
            value,obj,err=atomic(view,current,sid,p,reader,path,stage)
            if err:return end(err)
        else:
            ask,facts=reader.checkpoint(k,tr[k]['plan_subquestion'],prefix,view)
            before=reader.calls
            value=reader(ask,facts)
            path.append(dict(stage=stage,src='reader',q=ask,name=current,value=value,
                             evidence=[view.pool.text[t] for t in facts]))
            if not key(value):return end('budget' if reader.calls==before else 'refusal')
            obj=view.identify(value)
        if stage=='inner' and (key(value)==key(current) or (sid and sid==obj)):
            return end('self_link')
        if stage=='outer':
            record.update(bridge=path[0]['value'],old=tr[j]['answer'],new=value)
            if key(value)==key(tr[j]['answer']):return end('same_local')
        if stage!='inner':
            prefix.append(value)
        current,sid=value,obj
    return end('complete',result=current)

def policies(row):
    prior=row['base']
    expanded=row.get('result',prior)
    touched=row['path'][:2]
    backed=any(s.get('src')=='edit' for s in touched)
    unlocked=len(touched)==2 and touched[1].get('src')=='edit'
    return dict(expand=expanded,edis=expanded if backed else prior,
                outer=expanded if unlocked else prior)


