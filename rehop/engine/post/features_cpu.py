"""CPU-only, fixed feature extraction. The dev references are not input to this module."""
from setup_data import *
import re, os, hashlib
import numpy as np
os.environ['TOKENIZERS_PARALLELISM']='false'

def text_of(t):
    return t.replace('#','Alex')+'?'

def encode(seq):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    model=ort.InferenceSession(str(Path(os.environ['RUN_MODELS'])/'bge/model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    assert model.get_providers()==['CPUExecutionProvider']
    tok=Tokenizer.from_file(str(Path(os.environ['RUN_MODELS'])/'bge/tokenizer.json'))
    tok.enable_padding()
    out=np.empty((len(seq),384),np.float32)
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    for i in range(0,len(seq),32):
        ids=order[i:i+32]
        s=tok.encode_batch([seq[j] for j in ids])
        feed={k:np.asarray([getattr(x,v) for x in s],np.int64)
              for k,v in [('input_ids','ids'),('attention_mask','attention_mask'),('token_type_ids','type_ids')]}
        assert feed['input_ids'].shape[1]<=512
        cls=model.run(None,feed)[0][:,0,:]
        out[ids]=cls/np.linalg.norm(cls,axis=1,keepdims=True)
        if i%1024==0:print(i,len(seq),flush=True)
    assert np.isfinite(out).all()
    return out

def slots(doc):
    # Distance to the anchor on the dependency tree determines the proposed inner-to-outer order.
    root=next(t for t in doc if t.text=='Alex')
    dist={root.i:0};todo=[root]
    for t in todo:
        for c in [t.head,*t.children]:
            if c.i not in dist:
                todo.append(c);dist[c.i]=dist[t.i]+1
    items=[]
    for t in doc:
        if t==root or not t.is_alpha or t.pos_ not in {'NOUN','VERB','PROPN','ADJ','ADV'}:continue
        if t.lemma_.lower() in {'be','do','have','which','what','where','who','how','when','whose','there','also','most'}:continue
        # Keep a lexical head plus local dependents such as 'official language' or 'head of government'.
        span={t.i}
        for ch in t.children:
            if ch==root:continue
            if ch.dep_ in {'compound','amod','prt','advmod'} and ch.is_alpha:span.add(ch.i)
            if ch.dep_=='prep' and ch.text=='of':
                for obj in ch.children:
                    if obj!=root and obj.pos_=='NOUN' and obj.dep_=='pobj':
                        span.update([ch.i,obj.i])
        phrase=' '.join(doc[i].text for i in sorted(span))
        items.append(dict(token=t.text,lemma=t.lemma_.lower(),phrase=phrase,dep=t.dep_,head=t.head.lemma_.lower(),i=t.i,distance=dist.get(t.i,100)))
    items.sort(key=lambda x:(x['distance'],abs(x['i']-root.i),x['i']))
    return items

from graph_direct import slots as old_slots,vec
names=defaultdict(set)
for item in pool:
    for e,(s,p,o) in zip(item['requested_rewrite'],item['orig']['edit_triples'],strict=True):
        names[s].add(tuple(words(e['subject'])))
def bound_root(q):
    m=q['methods']['v4'];f=m['trace'][0];a=f['phase1']
    if a.get('action')!='BIND':return None
    i=a['fact_id']-1
    if not 0<=i<len(f['retrieved']):return None
    records=rec.get(f['retrieved'][i],set())
    if len(records)!=1:return None
    s,p,o=next(iter(records))
    if labels[s,p,o]!={f['answer']} or f['answer']!=a['value']:return None
    tokens=words(q['question'])
    matches={(i,i+len(name)) for name in names[s] if name and tuple(words(f['topic_entity']))==name
             for i in range(len(tokens)) if tuple(tokens[i:i+len(name)])==name}
    if len(matches)!=1:return None
    i,j=next(iter(matches))
    return [s,p,o,' '.join(tokens[:i]+['#']+tokens[j:])]
