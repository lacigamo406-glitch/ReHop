from resolve import *
from graph_direct import direct
extra={"roots":{}}
prior={}
@lru_cache(None)
def ranks(text):
    a=np.maximum.reduceat(vec[text]@M.T,offset)
    z=(a-a.mean())/max(1e-6,a.std())
    return {relations[i]:round(float(z[i]),2) for i in np.argsort(-a)}
def align(path,walk,trace,t):
    # Cover every graph step with evidence from a plan step or a bound answer.
    # One split or merged step allowed. Terminal relation must be present in final request.
    supports=[]
    cues=goals(t)
    for step in trace:
        scores=ranks(step['plan_subquestion'])
        supports.append({p for p in list(scores)[:3] if scores[p]>=1})
        tokens={stem(x) for x in words(step['plan_subquestion']) if len(x)>1}
        supports[-1].update(r for r,mentions in cues.items() if any(stem(y[1]) in tokens for y in mentions))
    if path[-1] not in list(ranks(trace[-1]['plan_subquestion']))[:3] or path[-1] not in supports[-1] or abs(len(trace)-len(path))>1:return False
    @lru_cache(None)
    def dp(i,j):
        if i==len(trace) or j==len(path):return i==len(trace) and j==len(path)
        def hit(k):return path[k] in supports[i] or norm(walk[k][-1])==norm(trace[i]['answer'])
        if len(trace)>len(path):
            ans=norm(trace[i]['answer'])
            stalled=bool(ans and ans in {norm(z['answer']) for z in trace[:i]})
            conflict=trace[i]['phase1'].get('reason')=='plan_conflict'
            if (stalled or conflict) and dp(i+1,j):return True
            if i+2==len(trace) and j+1==len(path) and ans==norm(walk[j][-1]) and hit(j) and path[j]==next(iter(ranks(trace[-1]['plan_subquestion']))) and trace[-1]['phase1'].get('action')=='DEFER':
                return True
        if not hit(j):return False
        if dp(i+1,j+1):return True
        if len(path)>len(trace) and j+1<len(path) and hit(j+1) and dp(i+1,j+2):return True
        return False
    return dp(0,0)
def repair(k,m):
    base=prior[k];status=base['dynamic']['status']
    if base['route']['both']!='v4':return dict(reason='protected')
    root=extra['roots'][k]
    if not root:return dict(reason='no_bound_root')
    s,p,o,t=root
    if qs[k][0] and s!=qs[k][0]:return dict(reason='different_root')
    # Filter possessive suffixes and other one-letter fragments from schema cues.
    g={r for r,items in goals(t).items() if any(len(x[1])>1 for x in items)}
    if p not in g or not 2<=len(g)<=4:return dict(reason='unresolved_goals')
    trace=m['trace'];family=terminal_family(t)
    # Expand only from the verified binding; allow one latent edge between two anchored relations.
    visits=0;possible=[]
    def search(subject,left,walk,mode):
        nonlocal visits
        if not left:
            path=[a[1] for a in walk]
            if family and path[-1] not in family:return
            if align(path,walk,trace,t):possible.append((mode,walk))
            return
        if len(walk)>=4:return
        for rel,obj in edges.get(subject,[]):
            visits+=1
            if any(edge[1]==rel for edge in walk):continue
            step=walk+[(subject,rel,obj,next(iter(labels[subject,rel,obj])))]
            if rel in left:
                search(obj,left-{rel},step,mode)
            elif len(left)==1 and rel in family and left<=family and not mode:
                search(obj,set(),step,'sense')
            elif len(left)==1 and not mode and rel==next(iter(ranks(trace[-1]['plan_subquestion']))) and len(trace)==len(g)+1 and norm(trace[-2]['answer'])==norm(step[-1][-1]):
                # Ambiguous cue shared between relations, disambiguated by the earlier binding and final plan.
                if any(rel in lexicon.get(stem(y[1]),set()) or rel in lexicon.get(stem(y[2]),set()) for y in goals(t)[next(iter(left))]):
                    search(obj,set(),step,'sense')
            elif not mode and len(walk)+len(left)<4 and len(trace)==len(g)+1:
                search(obj,left,step,'bridge')
    search(o,g-{p},[(s,p,o,next(iter(labels[s,p,o])))],'')
    if len(possible)!=1:return dict(reason='ambiguous' if possible else 'no_alignment',visits=visits)
    mode,walk=possible[0]
    answer=walk[-1][-1]
    if norm(answer)==norm(m['answer']):return dict(reason='agrees',visits=visits)
    return dict(reason='change',mode=mode or ('recover_root' if not qs[k][0] else 'realign'),answer=answer,walk=walk,visits=visits)
