"""Build graph routes with the per-question edit mask before running a reader."""
import sys
from common_d import H, dump, log, Counter, configure

rows = configure()
front_only = [
    dict(c=row['case_id'], i=i, final=m['answer'], cost=m['cost'], stop=m['failure'] or 'front')
    for row in rows for i, question in enumerate(row['questions'])
    for m in (question['methods']['v4'],)
]
dump(H / 'outputs_front.json', front_only)
if sys.argv[1] == 'front_only':
    sys.exit(0)

import graph
import policy_a as A
from conflict_priority import pending_conflict
co = A.Coordinator(graph.nlp)
log('CPU graph input',len(rows),'cases')
gs=graph.run(rows);tally=Counter();routes=[]
for n,r in enumerate(rows):
    c=r['case_id']
    for i,q in enumerate(r['questions']):
        g=gs[3*n+i]
        assert (c,i+1)==(g['id'],g['i'])
        v=q['methods']['v4']
        a=dict(id=c,index=i,question=q['question'],v1=g['final'])
        pick=None if v['failure'] else co.select(a,v,mode='strict')
        prot=A.key(v['answer'])!=A.key(a['v1'])
        assert not (prot and pick)
        tally['protected' if prot else (pick or {}).get('kind','retain')]+=1
        pending=pending_conflict(co,a,v,pick,prot)
        if pending:
            tally['pending_conflict']+=1
        routes.append(dict(a=a,pick=pick,protected=prot,pending_conflict=pending))
log('routes','live',dict(tally))
assert len(routes)==len(front_only)
dump(H/'live.routes.json',routes)
