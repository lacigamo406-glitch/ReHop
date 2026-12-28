import re
import unicodedata

def tokens(s):
    return tuple(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC',s or '').casefold()))

def contains(long,short):
    return bool(short) and any(long[i:i+len(short)]==short for i in range(len(long)-len(short)+1))

def phrase(t):
    z=t['subquestion'].split(' (Context:')[0]
    v=tokens(z)
    name=tokens(t['topic_entity'])
    if contains(v,name):
        i=next(i for i in range(len(v)) if v[i:i+len(name)]==name)
        v=v[:i]+('slot',)+v[i+len(name):]
    return ' '.join(v)


