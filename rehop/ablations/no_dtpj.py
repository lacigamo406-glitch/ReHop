"""Front + original endpoint safeguards only. No graph routing or suffix resolution."""
import os
import sys
from collections import Counter
from pathlib import Path
from snapshot import APP, require

sys.path[:0]=[str(APP/'post'),str(APP/'front'),str(APP/'front/pkg')]
from binding_scope import terminal, commit_terminal
from terminal_guard_v1 import needs_plain_retry, commit
from reader import LiveReader, LIMITS

def endpoint(view, question, v, rd):
    ans=v['answer']
    s=dict(front=ans,answer=ans,final=ans,stop='retain',pick=None,protected=False,
           path=[],guard=False)
    tr=v['trace']
    if v['failure']:
        require(not ans,'failed front produced a value')
        return dict(s,stop='failure',cost=dict(rd.cost),failure=v['failure'])
    require(tr and ans==tr[-1]['answer'],'incomplete front')
    t=tr[-1]
    values=[view.pool.facts[view.pool.text[f]].value for f in t['retrieved']]
    if needs_plain_retry(s,tr,values):
        s['guard']=True
        alt=rd(t['subquestion'],())
        s['final']=commit(ans,dict(answer=alt,stop='complete' if alt else 'abstain'))
    proposal=terminal(view,question,tr,s)
    if proposal:
        require(not s['guard'],'two terminal owners')
        before=rd.calls
        retry=rd(t['subquestion'],proposal['support'])
        proposal.update(retry=retry,outcome='read' if retry else
                        ('budget' if before==rd.calls else 'refusal'))
        s['subject_check']=proposal
    # The only absent claimant is terminal subject search.
    outcome=dict(baseline=s['final'],final=s['final'],review=dict(choice=None))
    s['final']=commit_terminal(outcome,proposal)
    s['cost']=dict(rd.cost)
    require(all(0<=v['cost'][k]<=rd.cost[k]<=limit for k,limit in LIMITS.items()),'budget')
    return s

def main():
    import post_gpu as pg
    from common_d import H, NO_ANCHOR, NO_POLICY, configure, dump, log
    require(not NO_ANCHOR and not NO_POLICY and os.environ['ABLATION']=='no_dtpj','wrong mode')
    require(not any((H/n).exists() for n in ('live.routes.json','terminal','outputs_no_search.json')),
            'unexpected DTPJ artifacts')
    front=configure()
    engine=pg.RunnerModel(Path(os.environ['SEVEN']),42,'bf16',int(os.environ['POST_GPU_MIB']))
    pipe=pg.EairPipeline(Path(os.environ['CONTRIEVER']),[f.statement for f in pg.A.mem.facts])
    pg.count=Counter()
    db=pg.install_journal(engine)
    rows=[]
    stats=Counter()
    try:
        for case in front:
            c=case['case_id']
            for i,item in enumerate(case['questions']):
                q=item['question']
                v=item['methods']['v4']
                rd=LiveReader(v['cost'],pipe,engine,q)
                s=endpoint(pg.A.e.views[c],q,v,rd)
                rows.append(dict(c=c,i=i,**s))
                stats['guards']+=s['guard']
                stats['subject_reviews']+='subject_check' in s
                stats['changed']+=s['front']!=s['final']
                stats['calls']+=rd.calls
                if len(rows)%600==0:
                    log('terminal only',len(rows),dict(stats),dict(pg.count))
        require(len(rows)==3*len(front) and stats['calls']==pg.count['calls'],'accounting')
        dump(H/'outputs.json',rows)
        dump(H/'post_cost.json',dict(terminal_only=dict(stats),strict_reader=dict(pg.count),
                                   peak_reserved_mib=engine.torch.cuda.max_memory_reserved()//2**20))
        log('terminal only complete',len(rows),dict(stats),dict(pg.count))
    finally:
        db.close()

if __name__=='__main__':
    main()
