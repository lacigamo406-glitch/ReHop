"""CPU only. Build the new routes before examining any old decision checksums."""
import os, sys
from collections import Counter
from pathlib import Path
from scope import HERE, read, write, context, items, digest

class Probe:
    def __init__(self,cost):
        self.cost=cost.copy()
        self.calls=0
        self.log=[]
    def __call__(self,query,support):
        self.calls+=1
        self.log.append((query,tuple(support)))
        return 'probe-result'

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    cd,cfg,front=context()
    import policy_a as A
    from no_dtpj import endpoint
    mode=cfg['mode']
    assert len(front)==cfg['cases']
    routes=[]
    selected=[]
    protected=[]
    tally=Counter()
    endpoint_counts=Counter()
    fail=Counter()
    if mode=='no_graph':
        import spacy
        from conflict_priority import pending_conflict
        spacy.require_cpu()
        nlp=spacy.load(Path(os.environ['RUN_MODELS'])/'en_core_web_sm/en_core_web_sm-3.8.0',exclude=['ner'])
        co=A.Coordinator(nlp)
    elif mode=='no_suffix':
        import graph
        graph_rows=iter(graph.run(front))
    else:
        assert mode=='no_both'
    for c,i,question,v in items(front):
        ans=v['answer']
        if v['failure']:fail[v['failure']]+=1
        if not cfg['selector']:
            assert all(t['phase1']['action']=='DEFER' and t['phase1']['reason'] in
                       ('disabled','state_recovery','subject_review') for t in v['trace'])
        if mode=='no_graph':
            # Recompute all decisions including wordings previously owned by the graph.
            a=dict(id=c,index=i,question=question,v1=ans)
            pick=None if v['failure'] else co.select(a,v,mode='strict')
            pending=pending_conflict(co,a,v,pick,False)
            routes.append(dict(a=a,pick=pick,protected=False,pending_conflict=pending))
            tally[(pick or {}).get('kind','retain')]+=1
            tally['pending']+=int(bool(pending))
        else:
            rd=Probe(v['cost'])
            result=endpoint(A.e.views[c],question,v,rd)
            review=result.get('subject_check')
            endpoint_counts['n']+=1
            endpoint_counts['guards']+=result['guard']
            endpoint_counts['reviews']+=bool(review)
            assert rd.calls==int(result['guard'])+int(bool(review))<=1
            if rd.calls:
                support=tuple(review['support']) if review else ()
                assert rd.log==[(v['trace'][-1]['subquestion'],support)] and result['final']=='probe-result'
            else:assert result['final']==ans
            if mode=='no_suffix':
                g=next(graph_rows)
                assert (c,i+1)==(g['id'],g['i'])
                a=dict(id=c,index=i,question=question,v1=g['final'])
                owned=A.key(ans)!=A.key(g['final'])
                if owned:
                    assert not v['failure']
                    protected.append([c,i,g['final']])
                routes.append(dict(a=a,pick=None,protected=owned,pending_conflict=None))
                tally['graph' if owned else 'retain']+=1
                tally['raw_only']+=int(not owned and g['final']!=ans)
            else:owned=False
            if not owned:
                tally['eligible_guard']+=result['guard']
                tally['eligible_review']+=bool(review)
    if mode=='no_suffix':
        assert next(graph_rows,None) is None
    else:assert 'graph' not in sys.modules
    result=dict(name=cd.H.name,mode=mode,front=cfg['front'],failures=dict(fail),
                events=dict(tally),endpoint_probe=dict(endpoint_counts),wordings=len(front)*3)
    routefile=cd.H/'live.routes.json'
    if mode=='no_both':
        assert not routes and not routefile.exists()
    else:
        assert len(routes)==len(front)*3
        cd.dump(routefile,routes)
        result['route_sha']=digest(routefile)
    write(cd.H/'preflight.json',result)
    print('PASS',result,flush=True)

if __name__=='__main__':run()
