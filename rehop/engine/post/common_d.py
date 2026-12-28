"""Shared, per-job settings. Only masked inputs, frozen assets and inference outputs."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import time

if not __debug__:
    raise RuntimeError("Run without Python optimization to keep the evidence checks enabled")
D = Path(__file__).resolve().parent
FRONT = D.parent / 'front'
PK = FRONT / 'pkg'
H = Path(os.environ['JOB']).resolve(strict=True)
INPUT = H / 'test_inputs.json'
ALIAS = FRONT / 'aliases.json'
sys.path[:0] = [str(PK), str(FRONT)]
os.environ.update(RUN_INPUTS=str(INPUT), RUN_ALIAS=str(ALIAS))
NO_ANCHOR = os.environ.get('NO_ANCHOR', '0') == '1'
NO_POLICY = os.environ.get('NO_POLICY', '0') == '1'


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def log(*args):
    print(time.strftime('%F %T'), *args, flush=True)


def check(path, want):
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise ValueError(f"Unexpected asset {path.name}")


def configure():
    import policy_a as A
    check(FRONT/'features.json', 'e7d9669d9ca6d3796e559a066910cd472c357bcb3ca94c88a8c5dff53de77a18')
    check(FRONT/'emb.npy', '5cc128629e88a104ee1afd6063327085b88883f3b9da8f5fd88a955da31e8687')
    check(ALIAS, '681c6536a5962cae844501d2932fdd8fcc194fd7b78b22874d677fd9d4e05137')
    db = load(INPUT)
    rows = load(H/'front.json')
    assert set(db) == {'cases','facts'} and len(db['cases']) == len(rows) > 0
    A.configure(db, load(ALIAS)['aliases'], load(FRONT/'features.json')['bank'])
    from reader import LIMITS
    for src, row in zip(db['cases'], rows, strict=True):
        assert set(src) == {'case_id', 'hidden', 'questions'}
        assert row['case_id'] == src['case_id'] and len(row['questions']) == 3
        assert src['questions'] == [q['question'] for q in row['questions']]
        view = A.e.views[row['case_id']]
        assert all(0 <= t < len(A.mem.facts) for t in view.hidden)
        for q in row['questions']:
            v = q['methods']['v4']
            assert v['failure'] or len(v['trace']) == len(v['state']['plan']) > 0
            assert all(0 <= v['cost'][s] <= n for s, n in LIMITS.items())
            for step in v['trace']:
                if NO_POLICY:
                    assert step['phase1']['action'] == 'DEFER'
                if NO_ANCHOR:
                    assert 'subject_check' not in step
                assert len(step['retrieved']) <= 8
                assert not view.hidden.intersection(A.mem.text[f] for f in step['retrieved'])
                view.bound_fact(step)
    return rows
