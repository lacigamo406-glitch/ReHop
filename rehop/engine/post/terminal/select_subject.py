"""Inference only. Pairwise order check over the same list without endpoint labels."""
from .common import *
import unicodedata

def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s or '').strip().strip('"“”').strip().rstrip('.').casefold().split())
aliases=read(aliasfile)['aliases']
byname=defaultdict(set)
for index,fact in enumerate(F):byname[norm(fact[3])].add(index)
def entity(s,hidden):
    k=norm(s);m={F[u][0] for u in byname[k] if u not in hidden}
    if k in aliases:m.add(aliases[k])
    return next(iter(m)) if len(m)==1 else None
def prepare():
    prior=read(H/'prior.json')
    data=searches(H/'search.jsonl')
    rules={(r['c'],r['i']):(r['p'],r['prob']) for r in read(H/'chosen.json')}
    assert data.keys()==rules.keys()==info.keys()
    result={};requests={}
    def s(name,l,n):
        u,m=prior[name]
        return l/n-.5*u/m
    for k,j in info.items():
        v4=v[k]['methods']['v4']
        before=base[k]
        row=data[k];p,conf=rules[k];pool=key(k,p)[2]
        assert all(key(tuple(x),rules[tuple(x)][0])==key(k,p) for x in row['keys'])
        assert row['size']==len({F[u][3] for u in pool})
        old=j['old'];free,lf,nf,complete=row['free']
        raw=before['final']
        prev=s(old,*row['old']);fs=s(free,lf,nf)
        old_id=entity(old,j['hidden'])
        ranked=[]
        for ids,lp,n in row['finished']:
            name=F[ids[0]][3]
            assert ids==[u for u in pool if F[u][3]==name] and prior[name][1]==n
            ranked.append((ids,s(name,lp,n)))
        ranked.sort(key=lambda z:(-z[1],F[z[0][0]][3]))
        guard=any(old_id==F[u][0] and norm(F[u][5])==norm(raw) and
                  F[u][4].format(F[u][3])+' '+F[u][5] in v4['trace'][-1]['retrieved'] for u in pool)
        eligible=(v4['trace'][-2]['phase1']['action']=='DEFER' and not before['protected'] and
                  before['pick'] is None and before['stop']=='retain' and before['front']==raw and
                  not v4['failure'] and conf>=.80 and p!='other')
        def unambiguous(ids):
            f=F[ids[0]]
            return len(ids)==1 and entity(f[3],j['hidden'])==f[0] and sum(F[u][0]==f[0] for u in pool)==1
        assert not before['guard']
        audit=dict(rel=p,confidence=conf,eligible=eligible,guard=guard,rank=[a for a,_ in ranked[:5]],free=free,
                   vote=None,decision=raw,choice=None,possible={},reason='ineligible')
        result[k]=audit
        if row.get('irreversible'):
            audit['reason']='irreversible_name'
            continue
        if not eligible or guard or not ranked or not complete:
            if guard:audit['reason']='prior_evidence'
            continue
        # One option per entity. Alias resolution is frozen and independent of labels.
        options={};possible={}
        for ids,score in ranked[:5]:
            if not unambiguous(ids):continue
            u=ids[0];f=F[u]
            options[f[0]]=f[3]
            if f[0]!=old_id:possible[f[0]]=u
        for name in (old,free):
            if norm(name):options.setdefault(entity(name,j['hidden']) or 'literal-'+norm(name),name)
        if not possible or len(options)<2:
            audit['reason']='no_competition'
            continue
        audit['possible']=possible
        task=('Answer this single factual question. Choose the entity that actually satisfies the requested relation to the stated subject. '
              'If context is given, use it to resolve references. If none fits or you are unsure, choose the last option.\nQuestion: '+j['q'])
        requests[k]=pair(task,options,'None of these or insufficient information.')
    return result,requests

def route(engine=None):
    res,qs=prepare()
    table=infer(engine,qs,'subject') if engine is not None else read(H/'subject_model.json')['table']
    assert set(table)=={uid(z['text']) for r in qs.values() for z in r}
    for k,rs in qs.items():
        win,tops=judge(rs,table)
        a=res[k];a['vote']=tops
        if not win:
            a['reason']='uncertain' if tops[0][0]==tops[1][0] else 'disagree'
        elif win not in a['possible']:a['reason']='no_matching_edit'
        else:
            assert not a['guard'] and not base[k]['guard'] and a['eligible']
            u=a['possible'][win]
            view=memory.view(info[k]['hidden'])
            edges=view.lookup(win,a['rel'])
            if len(edges)!=1 or edges[0]!=memory.facts[u]:
                a['reason']='invalid_binding'
                continue
            edge=edges[0]
            assert edge.subject==win and edge.predicate==a['rel'] and u not in view.hidden
            # Commit only after the masked lookup succeeds. A changed subject invalidates the old terminal value.
            a.update(decision=edge.value,choice=u,reason='picked',
                     suffix=dict(replaces=info[k]['old'],subject=edge.name,sid=win,
                                 relation=edge.predicate,object_id=edge.obj,source=edge.statement))
    for k,reason in blocked.items():
        assert k not in res
        res[k]=dict(decision=base[k]['final'],choice=None,reason=reason)
    assert len(res)==len(v) and all(not b['guard'] or (res[k]['decision']==b['final'] and res[k]['choice'] is None) for k,b in base.items())
    print('subject requests',len(qs),Counter(r['reason'] for r in res.values()))
    return [dict(c=c,i=i,baseline=base[c,i]['final'],final=res[c,i]['decision'],review=res[c,i]) for c,i in sorted(v)]
