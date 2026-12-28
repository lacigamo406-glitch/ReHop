"""Rebuild the exact 30-case samples and check the archived Qwen-7B measurements."""
import csv
import hashlib
import json
import random
from pathlib import Path
from .prepare import digest
from .score import SPLITS, check

DATA = Path(__file__).resolve().parents[1]/'results'/'efficiency'
METHODS = {'ReHop','EAIR','MeLLo','DecKER-BoN6','CHECK-ReFinED','PokeMQA','GWalk'}


def materialize(work):
    bench = work/'bench'
    bench.mkdir(parents=True, exist_ok=True)
    with (DATA/'profile.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 14, 'Incomplete efficiency report')
    for split, (n, _, _, _, sha) in SPLITS.items():
        p = work/'inputs'/f'{split}.json'
        check(digest(p) == sha, 'Changed input')
        db = json.loads(p.read_bytes())
        indices = sorted(random.Random(42).sample(range(n), 30))
        db['cases'] = [db['cases'][i] for i in indices]
        raw = (json.dumps(db, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()
        sid = hashlib.sha256(raw).hexdigest()
        selection = DATA/f'{split}_selection.json'
        expected = json.loads(selection.read_text())
        check(expected == dict(split=split,seed=42,source=sha,sample_sha=sid,indices=indices,
            ids=[r['case_id'] for r in db['cases']],facts=len(db['facts']),
            hidden=sum(len(r['hidden']) for r in db['cases']),n_questions=90), 'Sample changed')
        selected = [r for r in rows if r['dataset'] == split]
        check({r['method'] for r in selected} == METHODS, 'Missing method')
        for row in selected:
            check(row['questions']=='30' and row['wordings']=='90' and row['sample_sha']==sid,
                  'Unpaired sample')
            check(abs(float(row['online_total_s'])/90-float(row['online_seconds_per_wording'])) < 2e-6,
                  'Inconsistent timing')
        for path, payload in ((bench/f'{split}.json',raw),(bench/selection.name,selection.read_bytes())):
            if path.exists():
                check(path.read_bytes() == payload, 'Existing efficiency sample changed')
            else:
                path.write_bytes(payload)
    return dict(verified_profiles=len(rows), cases_per_split=30, wordings_per_split=90)
