"""Read only the current job's masked graph, trace and upstream decisions."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from common_d import H as P, FRONT, ALIAS as aliasfile, INPUT, check, load as read, dump
from . import probe
import core
from controller import Memory

H=P/'terminal'
H.mkdir(exist_ok=True)
check(FRONT/'EAIR/prompt/qa_prompt.json','ee7b4be7f2cf1a1f4683aeef610ae77157d0fa00ab91c6b872a6be170cfc23aa')
db=read(INPUT)
qa=read(FRONT/'EAIR/prompt/qa_prompt.json')
schema=read(FRONT/'features.json')['bank']
F=db['facts']
memory=Memory(F,read(aliasfile)['aliases'])
cases={r['case_id']:r for r in db['cases']}
v={(r['case_id'],i):q for r in read(P/'front.json') for i,q in enumerate(r['questions'])}
base={(r['c'],r['i']):r for r in read(P/'strict.json')}
assert len(base)==len(v)==3*len(cases) and set(v)==set(base)
def block(v4,state):
    # Once the ordinary reader has taken the endpoint, no later lookup may change it.
    if state['guard']:return 'terminal_guard'
    if state['protected'] or state['pick'] is not None or state['stop']!='retain':return 'dtpj'
    if state['front']!=state['final'] or v4['failure']:return 'retained'
    tr=v4['trace']
    if len(tr)<2 or not tr[-1]['topic_entity']:return 'no_prior_task'
    if tr[-2]['phase1']['action']!='DEFER':return 'bound'
    return None
info={};slots={};blocked={}
for k,q in v.items():
    c,i=k
    case=cases[c];m=q['methods']['v4'];tr=m['trace']
    assert case['questions'][i]==q['question'] and m['answer']==base[k]['front']
    why=block(m,base[k])
    if why:
        blocked[k]=why
        continue
    info[k]=dict(c=c,i=i,q=tr[-2]['subquestion'],old=tr[-1]['topic_entity'],
                 plan=tr[-1]['plan_subquestion'],hidden=tuple(case['hidden']))
    slots[k]=core.decode(m)[-1]
assert len(blocked)+len(info)==len(v)
byrel=defaultdict(list)
for u,x in enumerate(F):byrel[x[1]].append(u)
def key(k,p):
    j=info[k]
    return j['q'],j['old'],tuple(i for i in byrel[p] if i not in j['hidden'])
def searches(path):
    seen={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            for k in row['keys']:
                if tuple(k) in seen:
                    raise ValueError('A wording has multiple terminal searches')
                seen[tuple(k)]=row
    return seen
def uid(text):
    return hashlib.sha256(text.encode()).hexdigest()
def pair(task,options,abstain):
    import string
    options=dict(options)
    order=sorted(options,key=lambda x:uid(task+'\n'+options[x]))
    assert 1<=len(options)<=24
    out=[]
    for ids in (order,order[::-1]):
        keys=ids+['?']
        letters=string.ascii_uppercase[:len(keys)]
        labels=[options[i] for i in ids]+[abstain]
        msg=task+'\n'+'\n'.join(L+'. '+name for L,name in zip(letters,labels))+'\nReply with only the letter of the best option.'
        out.append(dict(text=msg,letters=letters,keys=keys))
    return out
def infer(engine,requests,name):
    import torch,time
    tok=engine.tokenizer
    pool={uid(r['text']):r for rs in requests.values() for r in rs}
    ordered=sorted(pool,key=lambda d:(len(pool[d]['text']),d))
    print(name,len(requests),'pairs',len(ordered),'distinct prompts',flush=True)
    inputs=0;table={}
    with torch.inference_mode():
        for start in range(0,len(ordered),12):
            seq=ordered[start:start+12]
            prompts=[engine.render([{'role':'user','content':pool[d]['text']}]) for d in seq]
            x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(engine.device)
            mask=x.attention_mask;inputs+=int(mask.sum())
            z=engine.model(**x,position_ids=(mask.cumsum(-1)-1).clamp(min=0),use_cache=False,logits_to_keep=1).logits[:,-1].float()
            for d,zz in zip(seq,z):
                toks=[engine.choice_id(L) for L in pool[d]['letters']]
                assert len(set(toks))==len(toks)
                sub=zz[toks]
                probs=sub.softmax(0).tolist()
                mass=float((sub.logsumexp(0)-zz.logsumexp(0)).exp())
                table[d]=dict(probs=probs,mass=mass)
            if start%120==0:print(name,start+len(seq),len(ordered),flush=True)
    dump(H/(name+'_model.json'),dict(table=table,input_tokens=inputs,prompts=len(ordered)))
    print(name,'tokens',inputs,'peak_mib',torch.cuda.max_memory_reserved()//2**20,flush=True)
    return table
def judge(rs,table):
    tops=[]
    for r in rs:
        x=table[uid(r['text'])]
        probs=x['probs']
        assert len(probs)==len(r['keys']) and abs(sum(probs)-1)<1e-5
        i=probs.index(max(probs))
        tops.append([r['keys'][i],probs[i],x['mass']])
    a,b=tops
    return (a[0] if a[0]==b[0] and a[0]!='?' and min(a[1],b[1])>=0.8 else None),tops
