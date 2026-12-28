"""No multi-hop template retrieval. Tree slots + masked single-hop relation schema only."""
from setup_data import *
import numpy as np
from functools import lru_cache
from itertools import combinations
features=json.loads((HERE/'features.json').read_text())
slots=features['slots']; bank=features['bank']
vec=dict(zip(features['texts'],np.load(HERE/'emb.npy'),strict=True))
relations=list(bank)
ri={p:i for i,p in enumerate(relations)}
M=np.stack([vec[z] for p in relations for z in bank[p]])
offset=np.cumsum([0]+[len(z) for z in bank.values()])[:-1]
edges=defaultdict(list)
for (s,p),opts in allowed.items():
    if len(opts)==1 and p in ri:
        edges[s].append((p,next(iter(opts))))

@lru_cache(None)
def direct(s,t):
    if not s:return {'status':'no_root'}
    items=slots[t]
    if len(items)<2:return {'status':'no_slot'}
    V=np.stack([vec[x[k]] for x in items for k in ('phrase','lemma')])
    scores=np.maximum.reduceat(V@M.T,offset,axis=1).reshape(len(items),2,len(ri)).max(axis=1)
    z=(scores-scores.mean(axis=1,keepdims=True))/np.maximum(scores.std(axis=1,keepdims=True),1e-6)
    # A slot supports an edge only if it is among the top three and >=1 sd above the relation mean.
    supported=(z>=1)&(z>=np.sort(z,axis=1)[:,[-3]])
    # Enumerate paths with distinct evidence and an injective monotone match to the tree.
    frontier=[(s,[],[],0.)]; plans={}; visits=0
    while frontier:
        subject,path,align,value=frontier.pop()
        if len(path)>=4:continue
        for rel,obj in sorted(edges.get(subject,[])):
            visits+=1
            if any(e[0]==subject and e[1]==rel for e in path):continue
            label=next(iter(labels[subject,rel,obj]))
            for j in range(align[-1]+1 if align else 0,len(items)):
                if not supported[j,ri[rel]]:continue
                nxt=path+[[subject,rel,obj,label]]; a=align+[j]; v=value+float(z[j,ri[rel]]-1)
                frontier.append((obj,nxt,a,v))
                if len(nxt)>=2:
                    key=tuple(e[1] for e in nxt)
                    if key not in plans or v>plans[key][0]:plans[key]=(v,nxt,a)
    if not plans:return {'status':'no_alignment','visits':visits}
    ranked=sorted(plans,key=lambda k:(-plans[k][0],k))
    path=ranked[0];val,chain,align=plans[path]
    margin=val-plans[ranked[1]][0] if len(ranked)>1 else None
    if margin==0:return {'status':'ambiguous_edge','visits':visits}
    return dict(status='complete',path=path,walk=chain,answer=chain[-1][-1],visits=visits,
                top_end=relations[int(z[align[-1]].argmax())],score=val,margin=margin,mapping=[[items[j]['token'],p,round(float(z[j,ri[p]]),5)] for j,p in zip(align,path)])
