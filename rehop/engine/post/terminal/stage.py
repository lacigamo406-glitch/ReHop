from .common import *

def shortlist():
    keys=sorted(set(j['plan'] for k,j in info.items() if len(slots[k])!=1))
    all_texts=sorted(set(keys+[w for vals in schema.values() for w in vals]))
    if not keys:
        dump(H/'shortlist.json',{})
        return
    from features_cpu import encode
    vec=dict(zip(all_texts,encode(all_texts),strict=True))
    near={}
    for q in keys:
        scores={p:max(float(vec[q]@vec[t]) for t in texts) for p,texts in schema.items()}
        near[q]=sorted(scores,key=lambda p:(-scores[p],p))[:6]
    dump(H/'shortlist.json',near)
    print('BGE questions',len(near))
def relation_prompts():
    near=read(H/'shortlist.json')
    old=read(H/'relations.json')
    prompts={}
    for k,j in info.items():
        if len(slots[k])==1:continue
        q=j['plan']
        ps=set(near[q]+slots[k]+[p for p,_ in old[q]['top'] if p in schema])
        options={p:schema[p][2]+' ('+schema[p][1].replace('Alex','X')+')' for p in sorted(ps)}
        prev=v[k]['methods']['v4']['trace'][-2]['plan_subquestion']
        task=('Choose the database relation requested at the FINAL step. X is the output of the preceding task. '
            'Use the kind of entity X denotes and the direction of the question. Distinguish the attribute requested of X from information used to identify X. Select the closest available relation.\n'
            +'Full question: '+v[k]['question']+'\nTask defining X: '+prev+'\nFinal task: '+q)
        prompts[k]=pair(task,options,'No listed relation fits.')
    return prompts
def resolve(prompts,table):
    changed={}
    proposal=read(H/'relations.json')
    for k,j in info.items():
        a=slots[k]
        old,conf=(a[0],1.) if len(a)==1 else proposal[j['plan']]['top'][0]
        win=None;votes=[]
        if k in prompts:win,votes=judge(prompts[k],table)
        changed[k]=dict(c=k[0],i=k[1],p=win or old,prob=min(t[1] for t in votes) if win else conf,old=old,votes=votes)
    return changed
def modify(engine):
    import torch
    print('Terminal branch',len(info),'retained upstream',dict(Counter(blocked.values())),flush=True)
    unfilled=[j for k,j in info.items() if len(slots[k])!=1]
    with torch.inference_mode():
        proposals=probe.run(engine,unfilled,F,qa,12,classification=True)
    dump(H/'relations.json',proposals)
    prompts=relation_prompts()
    table=infer(engine,prompts,'relation')
    choices=resolve(prompts,table)
    dump(H/'chosen.json',list(choices.values()))
    print('Slot decisions',len(choices),'reclassified',sum(x['p']!=x['old'] for x in choices.values()),flush=True)
    tasks=[dict(info[k],relation=s['p']) for k,s in choices.items()]
    with torch.inference_mode():
        probe.run(engine,tasks,F,qa,int(os.environ.get("TRIE_BATCH","3")))
