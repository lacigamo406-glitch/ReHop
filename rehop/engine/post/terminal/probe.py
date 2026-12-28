"""Relation proposal and prior-corrected prefix search from the current query and visible labels only."""
import json,string,time
from common_d import H, dump, load as read
from collections import defaultdict,Counter
ROOT=H/'terminal'
BEAMS=10
def run(engine,jobs,facts,qa,batch,classification=False):
    import torch
    began=time.monotonic()
    def log(*args):print(round(time.monotonic()-began,1),*args,flush=True)
    tok=engine.tokenizer
    net=engine.model
    eos=tok.eos_token_id
    dev=engine.device
    enc=lambda x:tuple(tok.encode(x,add_special_tokens=False))
    chat=lambda text:engine.render([dict(role='system',content=text)])
    examples='\n\n'.join(f"Q: {e['Q']}\nA: {e['A']}" for e in qa['examples'])
    prompt=lambda q:chat(qa['template_no'].format(examples_block=examples,question=q))
    stats=Counter()
    def prefill(prompts,kv):
        x=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to(dev)
        mask=x.attention_mask
        pos=(mask.cumsum(-1)-1).clamp(min=0)
        res=net(**x,position_ids=pos,use_cache=kv,logits_to_keep=1)
        stats['prefill_tokens']+=int(mask.sum())
        return res.logits[:,-1].float(),res.past_key_values,mask
    def advance(cache,mask,parents,tokens):
        ids=torch.tensor(parents,device=dev,dtype=torch.long)
        cache.reorder_cache(ids)
        mask=mask.index_select(0,ids)
        pos=mask.sum(dim=1,keepdim=True)
        mask=torch.cat((mask,torch.ones_like(pos)),dim=1)
        x=torch.tensor(tokens,device=dev,dtype=torch.long).view(-1,1)
        y=net(input_ids=x,past_key_values=cache,position_ids=pos,attention_mask=mask,use_cache=True,logits_to_keep=1)
        stats['decode_tokens']+=len(tokens)
        return y.logits[:,-1].float(),y.past_key_values,mask
    schema=dict(sorted(set((f[1],f[4]) for f in facts)))
    assert all(schema[f[1]]==f[4] for f in facts)
    labels=list(schema)+['other']
    codes=string.ascii_letters[:len(labels)]
    codes_ids=[engine.choice_id(code) for code in codes]
    assert len(set(codes_ids))==len(labels)
    table='\n'.join(code+' = '+(schema[p].format('X')+' Y' if p in schema else 'none of these relations') for code,p in zip(codes,labels))
    def relprompt(query):
        return chat('Choose the relation asked for by the task. X is the given subject and Y is the requested answer. Ignore which entity fills X. Match the relation and its direction, including paraphrases. Output only one case-sensitive letter.\n'+table+'\nTask: '+query+'\nLetter:')
    if classification:
        rmap={}
        keys=sorted(set(j['plan'] for j in jobs),key=lambda z:(len(z),z))
        for start in range(0,len(keys),12):
            part=keys[start:start+12]
            logits,_,_=prefill([relprompt(q) for q in part],False)
            sub=logits[:,codes_ids]
            probs=sub.softmax(-1).tolist()
            mass=(sub.logsumexp(-1)-logits.logsumexp(-1)).exp().tolist()
            for q,row,m in zip(part,probs,mass):
                rmap[q]=dict(top=sorted(zip(labels,row),key=lambda z:-z[1])[:3],letter_mass=m)
            if start%60==0:log('relations',start+len(part),len(keys))
        dump(ROOT/'classification_cost.json',dict(stats,prompts=len(keys)))
        return rmap
    idx=defaultdict(list)
    for k,f in enumerate(facts):idx[f[1]].append(k)
    # Prefixes of canonical subject labels only. Hidden edits are removed before any search.
    toks={name:enc(name) for name in sorted({f[3] for f in facts})}
    # Never infer a subject from a token prefix that decodes to another name.
    # Distinct names may differ only in Unicode normalization on some tokenizers.
    def reversible(name):
        x=toks[name]
        return x and eos not in x and tok.decode(list(x),clean_up_tokenization_spaces=False)==name
    excluded={name for name in toks if not reversible(name)}
    stats['irreversible_names']=len(excluded)
    groups=defaultdict(list)
    for j in jobs:
        p=j['relation']
        pool=tuple(k for k in idx[p] if k not in j['hidden'])
        # Abstain for this whole group rather than silently deleting any option.
        if any(facts[k][3] in excluded for k in pool):
            stats['irreversible_abstain']+=1
        groups[(j['q'],j['old'],pool)].append((j['c'],j['i']))
    log('unique searches',len(groups),'max name length',max(map(len,toks.values())))
    # Each live row belongs either to the trie beam, a forced original answer, or unconstrained generation.
    def search(records):
        trees=[]; leaves=[]; results=[]
        for q,old,pool in records:
            tree=defaultdict(set); leaf=defaultdict(list)
            for k in pool:
                if facts[k][3] in excluded:continue
                path=toks[facts[k][3]]
                leaf[path].append(k)
                for a,b in enumerate(path):tree[path[:a]].add(b)
            trees.append({p:sorted(v) for p,v in tree.items()})
            leaves.append(leaf)
            results.append(dict(finished=[],old=None,free=None,
                                irreversible=any(facts[k][3] in excluded for k in pool),
                                size=len({facts[k][3] for k in pool})))
        z,cache,mask=prefill([prompt(q) for q,_,_ in records],True)
        prev=[enc(r[1]) for r in records]
        alive=[(b,(),0.,'root') for b in range(len(records))]
        links=list(range(len(records)))
        while alive:
            lp=z.log_softmax(-1).index_select(0,torch.tensor(links,device=dev))
            ends=lp[:,eos].tolist()
            greedy=lp.argmax(-1)
            
            greedy=greedy.tolist()
            js=[];vs=[];extra=[]
            for a,(b,pref,cum,kind) in enumerate(alive):
                if kind in ('root','beam'):
                    if pref in leaves[b]:
                        results[b]['finished'].append([leaves[b][pref],cum+ends[a],len(pref)+1])
                    children=trees[b].get(pref,())
                    js.extend([a]*len(children));vs.extend(children)
                if kind in ('root','old'):
                    if pref==prev[b]:results[b]['old']=[cum+ends[a],len(pref)+1]
                    else:
                        extra.append((a,prev[b][len(pref)],'old'))
                if kind in ('root','free'):
                    if greedy[a]==eos or len(pref)>=20:
                        results[b]['free']=[tok.decode(list(pref)),cum+ends[a],len(pref)+1,greedy[a]==eos]
                    else:
                        extra.append((a,greedy[a],'free'))
            # No renormalization within the trie: even a single allowed child pays full model surprisal.
            n=len(js)
            for a,v,_ in extra:js.append(a);vs.append(v)
            if not js:break
            vals=lp[torch.tensor(js,device=dev),torch.tensor(vs,device=dev)].tolist()
            keep=defaultdict(list); moves=[]
            for k,(a,v,delta) in enumerate(zip(js,vs,vals)):
                b,pref,cum,kind=alive[a]
                nxt=pref+(v,)
                if k<n:
                    keep[b].append((cum+delta,nxt,a,v))
                else:
                    dest=extra[k-n][2]
                    moves.append((a,v,(b,nxt,cum+delta,dest)))
            for b,opts in keep.items():
                for score,path,a,v in sorted(opts,key=lambda t:(-t[0],t[1]))[:BEAMS]:
                    moves.append((a,v,(b,path,score,'beam')))
            # All scoring modes share one physical cache row and logit vector per prefix.
            table={};links2=[]
            for a,v,_ in moves:
                key=(links[a],v)
                links2.append(table.setdefault(key,len(table)))
            assert len(table)==len(set((row[0],row[1]) for _,_,row in moves))
            z,cache,mask=advance(cache,mask,[a for a,v in table],[v for a,v in table])
            links=links2
            alive=[r for _,_,r in moves]
        for (q,old,pool),res in zip(records,results):
            assert res['old'] and res['free'] and (bool(res['finished'])==any(facts[k][3] not in excluded for k in pool))
            assert all(set(rr[0])<=set(pool) for rr in res['finished'])
            for ids,score,n in res['finished']:
                if facts[ids[0]][3]==old:assert [score,n]==res['old']
                if facts[ids[0]][3]==res['free'][0] and n==res['free'][2] and toks[facts[ids[0]][3]]==enc(res['free'][0]):
                    stats['free_compared']+=1
                    if [score,n]!=res['free'][1:3]:stats['free_tokenization_check']+=1
        return results
    ordered=sorted(groups,key=lambda r:(len(r[0]),r[0],r[1],r[2]))
    path=ROOT/'search.pending'
    todo=ordered
    if not 1<=batch<=12:raise ValueError('TRIE_BATCH must be in 1..12')
    with path.open('w',buffering=1) as f:
        for start in range(0,len(todo),batch):
            part=todo[start:start+batch]
            for key,out in zip(part,search(part)):
                print(json.dumps(dict(keys=groups[key],**out)),file=f)
            if start%(batch*5)==0:log('search',start+len(part),len(ordered),dict(stats))
    path.replace(ROOT/'search.jsonl')
    with (ROOT/'search.jsonl').open() as stream:
        rows=list(map(json.loads,stream))
    assert len(rows)==len(ordered)
    needed={r[1] for r in ordered}
    for v in rows:
        needed.update(facts[ids[0]][3] for ids,_,_ in v['finished'])
        needed.add(v['free'][0])
    log('prior names',len(needed))
    # Independent numerical checks against forced old-name scores. No reference answers.
    import random
    lookup={tuple(r['keys'][0]):r for r in rows}
    checks=[]
    for key in random.Random(42).sample(ordered,min(20,len(ordered))):
        q,answer,pool=key
        pref=enc(prompt(q))
        tail=enc(answer)
        ids=torch.tensor([pref+tail],device=dev)
        scores=net(input_ids=ids,use_cache=False,logits_to_keep=len(tail)+1).logits[0].float().log_softmax(-1)
        val=scores[torch.arange(len(tail)+1,device=dev),list(tail)+[eos]].sum().item()
        got,n=lookup[groups[key][0]]['old']
        checks.append([groups[key][0],val,got,n,abs(val-got)/n])
    dump(ROOT/'audit.json',checks)
    log('teacher forcing max abs diff per token',max((u[-1] for u in checks),default=0.))
    # Score strings under identical context without the subquestion. Cache common names across cases.
    def prior(names):
        query=enc(prompt('Name a single entity.'))
        pad=tok.pad_token_id
        seqs=[query+enc(n) for n in names]
        L=max(map(len,seqs))
        x=torch.tensor([t+(pad,)*(L-len(t)) for t in seqs],device=dev)
        state=net.model(input_ids=x,use_cache=False).last_hidden_state
        scores=[]
        for i,t in enumerate(seqs):
            scores.append([(i,j,t[j+1] if j+1<len(t) else eos) for j in range(len(query)-1,len(t))])
        a,b,v=map(list,zip(*(u for block in scores for u in block)))
        raw=net.lm_head(state[a,b]).float().log_softmax(-1)
        vals=raw[torch.arange(len(a),device=dev),v].tolist()
        stats['prior_tokens']+=sum(map(len,seqs))
        it=iter(vals)
        return [[sum(next(it) for _ in block),len(block)] for block in scores]
    ordered=sorted(needed,key=lambda n:(len(enc(n)),n))
    priors={}
    for j in range(0,len(ordered),32):
        names=ordered[j:j+32]
        priors.update(zip(names,prior(names)))
    dump(ROOT/'prior.json',priors)
    dump(ROOT/'search_cost.json',dict(stats,unique_searches=len(groups),prior_names=len(priors)))
    log('completed',len(jobs),'peak reserved MiB',torch.cuda.max_memory_reserved()//2**20,dict(stats))

