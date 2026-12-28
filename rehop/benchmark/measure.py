"""Frozen ReHop front and full-only post. Keep their separate model lifetimes."""
from protocol import *
import sqlite3,subprocess
from collections import Counter
job,s,rows,ix=init()
base=R/'engine'
fname=job/'test_inputs.json'
x,meta=sample(s)
if not fname.exists():write(fname,x)
assert read(fname)==x and sha(fname)==sha(H/(s+'.json'))
def front():
    sys.path.insert(0,str(base/'front'))
    import run as f
    source=f.INPUTS[known[s][1]]
    f.INPUTS[sha(fname)]=(source[0],len(rows),meta['facts'],meta['hidden'])
    sd,ds,key=f.prepare_inputs(fname)
    assert sd.info['cases']==rows
    cfg=f.configuration(ds,key)
    assert cfg['policy'] and cfg['anchor'] and cfg['batch']==2
    assert cfg['adapter_hash']=='7aa6ea32a68489defa067826dd9f68985f0f48b3571b8872db58fb9af18c1c28'
    engines=f.Engines(cfg,sd)
    journal=sqlite3.connect(':memory:')
    journal.execute('CREATE TABLE cache (k TEXT PRIMARY KEY,reply TEXT,tokens INTEGER)')
    clk=start(engines.reader.model,engines.policy)
    batch,physical=f.schedule(rows,sd,engines,journal,cfg)
    stats=stop(clk)
    f.validate(batch,rows,sd,cfg)
    journal.close()
    logical=Counter()
    for c in batch:
        for q in c['questions']:logical.update(q['methods']['v4']['cost'])
    f.dump(job/'front.json',batch)
    write(job/'front_cost.json',dict(stats=stats,cost=dict(logical),physical=dict(physical)))
def post(which):
    # Insert timing boundaries only. Leave model decisions and execution order unchanged.
    src=base/'post'/('post_'+which+'.py')
    sys.path.insert(0,str(src.parent))
    sys.argv=[str(src),'full_only']
    raw=src.read_text()
    if which=='cpu':
        needle='co = A.Coordinator(graph.nlp)'
        inject='_t0 = _timer()\n'
        tail="\n_writer(H/'cpu_cost.json',dict(seconds=_timer()-_t0))\n"
    else:
        needle='    states = strict_stage(front)'
        inject='    _clk = _start(engine.model)\n'
        tail="\n_writer(H/'gpu_cost.json',_stop(_clk))\n"
    assert raw.count(needle)==1
    raw=raw.replace(needle,inject+needle)+tail
    g=dict(__name__='__main__',__file__=str(src),_writer=write,_start=start,_stop=stop,_timer=time.monotonic)
    exec(compile(raw,str(src),'exec'),g)
def complete():
    f=read(job/'front_cost.json')
    p=read(job/'post_cost.json')
    a,b,c=f['stats'],read(job/'cpu_cost.json'),read(job/'gpu_cost.json')
    stats={k:max(a[k],c[k]) for k in ('peak_mib','allocated_mib','setup_peak_mib')}
    stats.update(seconds=a['seconds']+b['seconds']+c['seconds'],warmup=a['warmup']+c['warmup'])
    cost=Counter(f['cost'])
    for section in ['strict_reader','full_suffix_reader']:
        cost.update({k:p[section].get(k,0) for k in ('input_tokens','output_tokens','calls','sequences')})
    assert 'no_search_suffix_reader' not in p
    pred=read(job/'outputs.json')
    for k in ('input_tokens','output_tokens','sequences'):
        assert cost[k]==sum(v['cost'][k] for v in pred)
    term=p['terminal']
    cl,rel,sub,se=[term[k] for k in ('classification_cost','relation_model','subject_model','search_cost')]
    cost['score_input']=sum(o.get('input_tokens',0)+o.get('prefill_tokens',0)+o.get('prior_tokens',0) for o in (cl,rel,sub,se))
    cost['search_decode']=se.get('decode_tokens',0)
    cost['score_records']=sum(o.get('prompts',0) for o in (cl,rel,sub))+se.get('unique_searches',0)+se.get('prior_names',0)
    assert cost['phase1']>0
    finish(job,s,pred,cost,stats,front=f,cpu=b,gpu=c,post=p)
if len(sys.argv)>1:
    phase=sys.argv[1]
    if phase=='front':front()
    else:post(phase)
else:
    for k in ['front','cpu','gpu']:
        env=os.environ.copy()
        if k=='cpu':
            env.update(CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-Bu',__file__,k],check=True,env=env)
    complete()
