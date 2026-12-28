"""BF16 reader shared within a job. Charge each logical request including cache hits."""
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from common_d import H, D, FRONT, NO_ANCHOR, configure, dump, load, log
import policy_a as A
from reader import LiveReader, LIMITS
from binding_scope import terminal
from conflict_priority import try_recompute
from terminal_guard_v1 import needs_plain_retry, commit
from runtime_p1 import RunnerModel, EairPipeline
from inference import run


def install_journal(engine):
    # Fingerprint actual reader, rendering and generation implementation.
    import transformers
    model = Path(os.environ["SEVEN"]).resolve()
    scope = hashlib.sha256(str((model, transformers.__version__, engine.torch.__version__)).encode())
    for f in sorted(model.iterdir()):
        if f.suffix in (".json", ".model", ".safetensors", ".bin", ".jinja"):
            scope.update(str((f.name, f.stat().st_size, f.stat().st_mtime_ns)).encode())
    scope.update((FRONT / "runtime_p1.py").read_bytes())
    raw = engine.generate_eair
    db = sqlite3.connect(H / "post_requests.sqlite3", isolation_level=None)
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("CREATE TABLE IF NOT EXISTS answers (k TEXT PRIMARY KEY, response TEXT NOT NULL)")
    def memoize(batch):
        (req,) = batch
        assert req.stage in ("parametric", "fallback", "ecd") and not req.choices
        h = scope.copy()
        h.update(json.dumps([engine.eair_texts(req), req.stage, req.max_tokens]).encode())
        key = h.hexdigest()
        found = db.execute("SELECT response FROM answers WHERE k=?", (key,)).fetchone()
        if found is None:
            answer = next(iter(raw(batch)))
            db.execute("INSERT INTO answers VALUES (?,?)", (key, json.dumps(answer)))
            count["generated"] += 1
        else:
            answer = json.loads(found[0])
            count["shared"] += 1
        count["calls"] += 1
        count[req.stage] += 1
        count["sequences"] += len(req.messages)
        count["input_tokens"] += sum(len(engine.tokenizer.encode(t, add_special_tokens=False))
                                     for t in engine.eair_texts(req))
        count["output_tokens"] += answer[1]
        yield answer
    engine.generate_eair = memoize
    return db


def action(a,v,p,prot,pending):
    rd=LiveReader(v['cost'],pipe,engine,a['question'])
    ans,z=A.execute(a,v,p,rd)
    out=dict(c=a['id'],i=a['index'],pick=p,protected=prot,prior=a['v1'],front=v['answer'],answer=ans,stop=z['stop'],path=z['path'],guard=False)
    vals=[A.mem.facts[A.mem.text[f]].value for f in v['trace'][-1]['retrieved']]
    if needs_plain_retry(out,v['trace'],vals):
        out['guard']=True
        query=v['trace'][-1]['subquestion']
        new=rd(query,())
        ans=commit(ans,dict(answer=new,stop='complete' if new else 'abstain'))
        count['terminal_live']+=1
    assert all(v['cost'][s]<=rd.cost[s]<=n for s,n in LIMITS.items())
    out['final']=ans
    proposal=None if NO_ANCHOR else terminal(A.e.views[a['id']],a['question'],v['trace'],out)
    if proposal:
        # Staged only. Final authority remains with the existing subject resolver.
        calls=rd.calls
        retry=rd(v['trace'][-1]['subquestion'],proposal['support'])
        proposal.update(retry=retry,outcome='read' if retry else ('budget' if calls==rd.calls else 'refusal'))
        out['subject_check']=proposal
        count['terminal_subject_review']+=1
    # Stage the previous fallback first so a failed attempt cannot consume
    # the remaining budget needed to reproduce the original decision.
    if try_recompute(a,v,out,pending,rd):
        count['priority_committed']+=1
    if 'priority_review' in out:
        count['priority_attempted']+=1
    out.update(cost=rd.cost)
    assert all(rd.cost[s]<=n for s,n in LIMITS.items())
    return out


def strict_stage(front):
    routes = iter(load(H/'live.routes.json'))
    out = []
    for row in front:
        c = row['case_id']
        for i,q in enumerate(row['questions']):
            route = next(routes)
            a = route['a']
            assert (a['id'],a['index'],a['question']) == (c,i,q['question'])
            v = q['methods']['v4']
            if v['failure']:
                out.append(dict(c=c,i=i,pick=None,protected=True,prior=None,front=v['answer'],
                                answer=v['answer'],stop='failure',path=[],guard=False,
                                final=v['answer'],cost=v['cost']))
            else:
                out.append(action(a,v,route['pick'],route['protected'],route['pending_conflict']))
            if len(out)%150==0:
                log('strict stage', len(out), 'of', 3*len(front), dict(count))
    assert next(routes,None) is None and len(out)==3*len(front)
    dump(H/'strict.json', out)
    return out


def search():
    from terminal import stage, select_subject
    stage.shortlist()
    stage.modify(engine)
    result = select_subject.route(engine)
    dump(H/'terminal/outputs.json', result)
    # Recheck votes and graph bindings from the saved distributions.
    assert result == select_subject.route()
    return result


def resolve_batch(front, states, reviews, name):
    def factory(question, cost):
        return LiveReader(cost,pipe,engine,question)
    output = []
    for row, prior in zip(run(front,states,reviews,A,factory), states, strict=True):
        assert (row['c'],row['i']) == (prior['c'],prior['i'])
        assert all(prior['cost'][s] <= row['cost'][s] <= n for s,n in LIMITS.items())
        assert row['committed'] or row['final']==row['prior']
        output.append(row)
        if len(output)%300==0:
            log(name,len(output),'of',len(states),dict(count))
    assert len(output)==3*len(front)
    dump(H/name, output)
    return output


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('full','no_search','full_only')
    front = configure()
    engine = RunnerModel(Path(os.environ['SEVEN']),42,'bf16',int(os.getenv('POST_GPU_MIB','21000')))
    pipe = EairPipeline(Path(os.environ['CONTRIEVER']),[f.statement for f in A.mem.facts])
    count = Counter()
    db = install_journal(engine)
    cost = {}
    states = strict_stage(front)
    cost['strict_reader'] = dict(count)
    count.clear()
    if mode != 'no_search':
        reviews = search()
        cost['terminal'] = {
            n:{k:v for k,v in load(H/'terminal'/f'{n}.json').items() if k!='table'}
            for n in ('classification_cost','relation_model','search_cost','subject_model')
        }
        cost['terminal']['picked'] = sum(r['review']['choice'] is not None for r in reviews)
        resolve_batch(front, states, reviews, 'outputs.json')
        cost['full_suffix_reader'] = dict(count)
        count.clear()
    if mode != 'full_only':
        # A previously accepted search could suppress a subsequent trial.
        # Re-run the resolver over all wording states with that review absent.
        resolve_batch(front, states, None, 'outputs_no_search.json')
        cost['no_search_suffix_reader'] = dict(count)
    db.close()
    cost['peak_reserved_mib'] = engine.torch.cuda.max_memory_reserved()//2**20
    dump(H/'post_cost.json',cost)
    log('complete',mode,'wordings',len(states),cost)
