"""The two jobs without §4.3. Use the frozen endpoint and the unchanged BF16 reader."""
import os
from collections import Counter
from pathlib import Path
from scope import context,items,read,digest

def graph_endpoint(view,v,state):
    from dependency import endpoint
    assert state['pick'] is None and not state['path'] and 'priority_review' not in state
    assert state['stop'] in ('failure','retain')
    if state['protected']:
        assert not state['guard'] and 'subject_check' not in state
        assert state['final']==state['prior'] and all(v['cost'][k]==value for k,value in state['cost'].items())
    final=endpoint(view,v['trace'],state,
                   dict(baseline=state['final'],final=state['final'],review=dict(choice=None)))
    return dict(state,final=final)

def execute(cd,cfg,front,pg):
    from no_dtpj import endpoint
    assert not cfg['suffix_trial'] and not cfg['local_repair'] and not cfg['terminal_search']
    assert not (cd.H/'terminal').exists()
    graph=cfg['graph']
    if graph:
        # Only a graph decision is admissible. Never attempt a conflict trial.
        assert cfg['mode']=='no_suffix' and cfg['selector']
        assert digest(cd.H/'live.routes.json')==read(cd.H/'preflight.json')['route_sha']
        routes=read(cd.H/'live.routes.json')
        for route in routes:
            assert route['pick'] is None and route['pending_conflict'] is None
        def no_trial(a,v,s,pending,reader):
            assert pending is None and s['pick'] is None
            return False
        pg.try_recompute=no_trial
        states=iter(pg.strict_stage(front))
    else:
        assert cfg['mode']=='no_both' and not cfg['selector']
        assert not (cd.H/'live.routes.json').exists()
    rows=[]
    stats=Counter()
    for c,i,q,v in items(front):
        view=pg.A.e.views[c]
        if graph:
            state=next(states)
            assert (state['c'],state['i'],state['front'])==(c,i,v['answer'])
            row=graph_endpoint(view,v,state)
        else:
            rd=pg.LiveReader(v['cost'],pg.pipe,pg.engine,q)
            row=dict(c=c,i=i,**endpoint(view,q,v,rd))
            stats['calls']+=rd.calls
        stats['protected_graph']+=int(row['protected'] and not v['failure'])
        stats['guards']+=row['guard']
        stats['subject_reviews']+='subject_check' in row
        stats['changed']+=row['final']!=v['answer']
        rows.append(row)
        if not graph and len(rows)%300==0:
            cd.log('terminal only',len(rows),'of',len(front)*3,dict(stats),dict(pg.count))
    assert len(rows)==3*len(front)
    if graph:assert next(states,None) is None
    else:assert stats['calls']==pg.count['calls']
    return rows,dict(stats)

def main():
    cd,cfg,front=context()
    import post_gpu as pg
    pg.engine=pg.RunnerModel(Path(os.environ['SEVEN']),42,'bf16',int(os.environ['POST_GPU_MIB']))
    pg.pipe=pg.EairPipeline(Path(os.environ['CONTRIEVER']),[f.statement for f in pg.A.mem.facts])
    pg.count=Counter()
    db=pg.install_journal(pg.engine)
    try:
        rows,stats=execute(cd,cfg,front,pg)
        cd.dump(cd.H/'outputs.json',rows)
        cd.dump(cd.H/'post_cost.json',dict(endpoint=stats,strict_reader=dict(pg.count),
                peak_reserved_mib=pg.engine.torch.cuda.max_memory_reserved()//2**20))
        cd.log('complete',cfg['mode'],len(rows),stats,dict(pg.count))
    finally:db.close()
if __name__=='__main__':main()
