"""Identical input binding and clocks for the seven Qwen2.5-7B BF16 methods."""
import hashlib,json,os,random,sys,time
from pathlib import Path
H=Path(os.environ['JOB']).resolve().parent.parent
R=H.parent
def read(p):return json.loads(Path(p).read_bytes())
def write(p,o):
    p=Path(p)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n')
    tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return time.strftime('%F %T %z')
seed=42
known={'cf':(3000,'7a06997c05e27e6f8ae55beecc1dc48f28a48fa402a3a2b517cdb90c936d549b'),
       'trm':(1864,'89ccc8f0fa95dbce952ee3240b053476a7bcc620c28d18c476970cde95b378cf')}
methods=['gwalk','decker','mello','eair','rehop','check','poke']
def sample(s):
    f=R/'inputs'/(s+'.json')
    n,sig=known[s]
    assert sha(f)==sig
    x=read(f)
    assert len(x['cases'])==n and set(x)=={'cases','facts'}
    ix=sorted(random.Random(seed).sample(range(n),30))
    x['cases']=[x['cases'][i] for i in ix]
    ids=[z['case_id'] for z in x['cases']]
    assert len(set(ids))==30 and all(len(z['questions'])==3 and set(z)=={'case_id','questions','hidden'} for z in x['cases'])
    return x,dict(split=s,seed=seed,indices=ix,ids=ids,n_questions=90,facts=len(x['facts']),hidden=sum(len(z['hidden']) for z in x['cases']),source=sig)
def prepare():
    for s in known:
        x,c=sample(s)
        p=H/(s+'.json')
        if not p.exists():write(p,x)
        assert read(p)==x
        c['sample_sha']=sha(p)
        f=H/(s+'_selection.json')
        if not f.exists():write(f,c)
        assert read(f)==c
def get(s):
    x,c=sample(s)
    p=H/(s+'.json')
    assert sha(p)==read(H/(s+'_selection.json'))['sample_sha'] and read(p)==x
    return x,c['indices']
def validate(s,out):
    x,_=get(s)
    assert [(int(r['c']),int(r['i'])) for r in out]==[(int(z['case_id']),j) for z in x['cases'] for j in range(3)]
    assert any((r['final'] or '').strip() for r in out)
def init():
    job=Path(os.environ['JOB'])
    s=os.environ['SPLIT']
    x,ix=get(s)
    assert job.parent.parent==H and not (job/'metrics.json').exists()
    return job,s,x['cases'],ix
def start(net,*more):
    import torch
    assert torch.cuda.device_count()==1
    before=time.monotonic()
    with torch.random.fork_rng(devices=[0]),torch.inference_mode():
        for model in [net,*more]:
            assert model is not None
            ids=torch.tensor([[1,2,3,4,5,6,7,8]],device='cuda')
            model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),pad_token_id=0,
                           max_new_tokens=4,min_new_tokens=4,do_sample=False,num_beams=1,use_cache=True)
    torch.cuda.synchronize()
    loadpeak=torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    print(now(),'MEASURE_START',flush=True)
    return time.monotonic(),time.monotonic()-before,loadpeak
def stop(clock):
    import torch
    torch.cuda.synchronize()
    elapsed=time.monotonic()-clock[0]
    return dict(device=torch.cuda.get_device_name(0),seconds=elapsed,warmup=clock[1],peak_mib=torch.cuda.max_memory_reserved()/2**20,
                allocated_mib=torch.cuda.max_memory_allocated()/2**20,setup_peak_mib=clock[2]/2**20)
def finish(job,s,rows,cost,stats,**extra):
    validate(s,rows)
    assert stats['seconds']>0 and stats['peak_mib']>0
    assert all(cost[k]>0 for k in ('input_tokens','output_tokens','calls'))
    write(job/'predictions.json',rows)
    write(job/'metrics.json',dict(stats=stats,cost=dict(cost),n=len(rows),sample_sha=sha(H/(s+'.json')),
          outputs_sha=sha(job/'predictions.json'),extra=extra))
if __name__=='__main__':prepare()
