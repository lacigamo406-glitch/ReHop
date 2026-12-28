"""Build the stipulated visibility masks offline. Ship no gold paths to the reader."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from .score import SPLITS, raw_cases, check

ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / 'manifests'
TRAIN_SHA = '4a7b88a4ee8fa33b110a2392f7e14ba1b37c5bbcc64ea0cccfdc3f8c8b72c919'
ENGINE_SHA = 'b93811efe427e4227ec9e6873ad051372d93e8b003a827aab44c5845eb1d8abe'


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def manifest(name):
    out = {}
    for line in (MANIFESTS/name).read_text().splitlines():
        sha, file = line.split(maxsplit=1)
        check(file not in out and not Path(file).is_absolute() and '..' not in Path(file).parts, file)
        out[file] = sha
    return out


def verify_engine(folder, partial=False):
    check(digest(MANIFESTS/'sources.sha256') == ENGINE_SHA, 'Source manifest changed')
    files = manifest('sources.sha256')
    if partial:
        files = {k:v for k,v in files.items() if not k.startswith('front/EAIR/') and k!='front/aliases.json'}
    present = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
               if p.is_file() and '__pycache__' not in p.parts}
    check(present == set(files), f'Unexpected engine layout: {present ^ set(files)}')
    for name, sha in files.items():
        check(digest(folder/name) == sha, f'Engine mismatch: {name}')
    return len(files)


def assemble(work, eair, aliases=None, archive=None):
    verify_engine(ROOT/'engine', partial=True)
    target = work/'engine'
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)/'engine'
        shutil.copytree(ROOT/'engine', stage, ignore=shutil.ignore_patterns('__pycache__'))
        for name, sha in manifest('sources.sha256').items():
            if name.startswith('front/EAIR/'):
                source = eair/name.removeprefix('front/EAIR/')
                check(digest(source) == sha, f'Wrong EAIR revision: {name}')
                (stage/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, stage/name)
        check(aliases is None or archive is None, 'Provide one alias source')
        alias_file = stage/'front/aliases.json'
        if archive is not None:
            from .aliases import build
            build(archive, alias_file)
        else:
            src = aliases if aliases is not None else work/'aliases.json'
            if aliases is None and not src.exists() and target.exists():
                src = target/'front/aliases.json'
            check(src.is_file(), 'Supply --alias-archive or --aliases as documented')
            shutil.copyfile(src, alias_file)
        verify_engine(stage)
        if not target.exists():
            stage.rename(target)
    return verify_engine(target)


def make_inputs(rows):
    # Preserve first-occurrence ordering of edit keys. The conflict check uses
    # the rendered subject and prompt, as in the benchmark visibility protocol.
    facts, owners, templates = {}, {}, {}
    for row in rows:
        for edge, e in zip(row['orig']['edit_triples'], row['requested_rewrite'], strict=True):
            s, p, o = edge
            name, template, value = e['subject'], e['prompt'], e['target_new']['str']
            check((p, o) == (e['relation_id'], e['target_new']['id']), 'Unaligned edit')
            rec = [s, p, o, name, template, value]
            check(facts.setdefault((s, p), rec) == rec, 'Conflicting edit for one entity and relation')
            templates.setdefault(p, template)
            owners.setdefault((name, template), set()).add(row['case_id'])
    index = {(r[3], r[4]): i for i, r in enumerate(facts.values())}
    check(len(index) == len(facts), 'Duplicate rendered edit')
    cases = []
    for row in rows:
        case_id = row['case_id']
        path = row['orig']
        hidden = set()
        for (_, rel, _), (name, _, _) in zip(path['new_triples'], path['new_triples_labeled'], strict=True):
            key = name, templates.get(rel)
            if key in owners and case_id not in owners[key]:
                hidden.add(index[key])
        check(len(row['questions']) == 3, 'Missing wording')
        cases.append(dict(case_id=case_id, questions=row['questions'], hidden=sorted(hidden)))
    return dict(facts=list(facts.values()), cases=cases)


def prepare(work, dataset, eair, aliases=None, archive=None):
    work.mkdir(parents=True, exist_ok=True)
    report = dict(engine_files=assemble(work, eair, aliases, archive), splits={})
    (work/'inputs').mkdir(exist_ok=True)
    for split in SPLITS:
        data = make_inputs(raw_cases(dataset, split))
        raw = json.dumps(data, ensure_ascii=False).encode()
        sha = hashlib.sha256(raw).hexdigest()
        check(sha == SPLITS[split][-1], f'Different inference input for {split}: {sha}')
        path = work/'inputs'/f'{split}.json'
        if path.exists():
            check(digest(path) == sha, f'Refusing to overwrite {path}')
        else:
            with path.open('xb') as f:
                f.write(raw)
        report['splits'][split] = dict(cases=len(data['cases']), facts=len(data['facts']),
            hidden=sum(len(c['hidden']) for c in data['cases']), sha256=sha)
    return report
