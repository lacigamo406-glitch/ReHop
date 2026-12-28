"""Fixed two-factor ablations. All variants retain anchoring and both terminal safeguards."""
import json, os, sys
from pathlib import Path
from snapshot import HERE, APP, require, digest

def read(path):return json.loads(path.read_text())
def write(path,x):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(path)

def context():
    sys.path[:0]=[str(APP/'post'),str(APP/'front'),str(APP/'front/pkg')]
    import common_d as cd
    cfg=read(cd.H/'trial.json')
    assert cfg['mode'] in ('no_graph', 'no_suffix', 'no_both') and cfg['anchor']
    assert not cd.NO_ANCHOR and cd.NO_POLICY != cfg['selector']
    assert read(cd.H/'trial.json')==cfg and digest(cd.H/'front.json')==cfg['front'] and digest(cd.INPUT)==cfg['inputs']
    return cd, cfg, cd.configure()

def items(front):
    for row in front:
        for i,q in enumerate(row['questions']):
            yield row['case_id'],i,q['question'],q['methods']['v4']
