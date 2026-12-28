"""Plain EAIR control. Shared BF16 reader, no learned decision or dependency recomputation."""
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
FRONT = HERE.parent / 'front'
sys.path.insert(0, str(FRONT))
DISTRIBUTIONS = {
    '7a06997c05e27e6f8ae55beecc1dc48f28a48fa402a3a2b517cdb90c936d549b': ('CF-RM', 3000, 2791),
    '89ccc8f0fa95dbce952ee3240b053476a7bcc620c28d18c476970cde95b378cf': ('T-RM', 1864, 96),
    'e9b1bcfc0b72518bb20feeb9f3e14f3f1f9cec246a36b8ccc58384d9e954f5b2': ('smoke', 300, 5600),
}
BUDGET = (20, 32768, 1024)


def log(*args):
    print(time.strftime('%F %T'), *args, flush=True)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)


def load_inputs(path, smoke):
    raw = path.read_bytes()
    sha = digest(raw)
    if sha not in DISTRIBUTIONS:
        raise ValueError('Expected a frozen CF-RM or T-RM input, or the frozen dev input in SMOKE=1')
    name, size, width = DISTRIBUTIONS[sha]
    if (name == 'smoke') != smoke:
        raise ValueError('Smoke and formal inputs require separate jobs')
    source = json.loads(raw)
    assert set(source) == {'facts', 'cases'}
    # Match the original setup_data.rec insertion order. No aliases or answer table.
    texts = [template.format(subject) + ' ' + value
             for _, _, _, subject, template, value in source['facts']]
    assert len(texts) == len(set(texts)) == width
    cases = source['cases']
    assert len(cases) == len({c['case_id'] for c in cases}) == size
    assert all(set(c) == {'case_id', 'questions', 'hidden'} and len(c['questions']) == 3
               and all(0 <= x < width for x in c['hidden']) for c in cases)
    if smoke:
        cases = [cases[0], next(c for c in cases[1:] if c['hidden'])]
    return name, sha, texts, cases


def model_signature(root):
    root = Path(root).resolve()
    keys = sorted(p for p in root.iterdir() if p.is_file()
                  and p.suffix in {'.json', '.jinja', '.model', '.txt', '.bin', '.safetensors'})
    return {'path': str(root), 'files': {
        p.name: ([p.stat().st_size, p.stat().st_mtime_ns] if p.suffix in {'.bin', '.safetensors'}
                 else digest(p.read_bytes())) for p in keys}}


def verify_run(job, signature):
    manifest = job / 'eair_manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError('Checkpoint configuration mismatch. Use a new JOB')
    else:
        if (job / 'outputs.json').exists() or (job / 'eair_cache').exists():
            raise ValueError('Existing data without an EAIR manifest. Use a new JOB')
        save(manifest, signature)


def setup_pipeline(pipe, texts):
    pipe.select_evidence = False
    assert list(pipe.texts) == texts

    @functools.lru_cache(4096)
    def pattern(entity):
        name = pipe.utils.normalize_entity_text(entity)
        return re.compile(r'\b' + re.escape(name) + r'\b') if name else None

    lower = {t: t.lower() for t in texts}

    def contains(entity, text):
        p = pattern(entity)
        return bool(p and p.search(lower[text]))

    pipe.utils.entity_in_text = contains


def request_strings(engine, req):
    strings = list(engine.eair_texts(req))
    expected = 2 if req.stage == 'ecd' else 1
    assert req.stage in ('root', 'plan', 'ecd', 'parametric', 'fallback')
    assert len(strings) == len(req.messages) == expected
    assert not req.choices and all(isinstance(t, str) and t for t in strings)
    if expected == 2:
        assert strings[0] != strings[1]
    return strings


def run_batch(cases, offset, pipe, engine, generate, journal):
    """Keep original prompt order and replay completed requests in the original batches."""
    todo, output = [], []
    waiting = defaultdict(list)
    ids = tuple(range(len(pipe.texts)))
    for c in cases:
        hidden = set(c['hidden'])
        visible = tuple(i for i in ids if i not in hidden) if hidden else ids
        for i, q in enumerate(c['questions']):
            row = dict(c=c['case_id'], i=i, question=q, trace=[], state={}, cost=Counter(), requests=[])
            program = pipe.reason(q, visible, row['trace'], state=row['state'])
            todo.append((row, program, None))
            output.append(row)

    def feed(row, program, key, pair):
        text, tokens = pair
        req = row['requests'][-1]
        assert isinstance(text, str) and 0 <= tokens <= req['sequences'] * req['max_tokens']
        req.update(key=key, response=text, output_tokens=tokens)
        row['cost']['output_tokens'] += tokens
        todo.append((row, program, text))

    served = set()
    while todo:
        groups = defaultdict(dict)
        replay = {}
        while todo:
            row, program, reply = todo.pop()
            try:
                req = program.send(reply)
            except StopIteration as done:
                answer, failure = done.value
                row.update(final='' if failure else answer, failure=failure)
                continue
            strings = request_strings(engine, req)
            n = len(strings)
            size = sum(len(engine.tokenizer.encode(t, add_special_tokens=False)) for t in strings)
            cost = row['cost']
            if (cost['sequences'] + n > BUDGET[0] or cost['input_tokens'] + size > BUDGET[1]
                    or cost['output_tokens'] + n * req.max_tokens > BUDGET[2]):
                if req.optional:
                    todo.append((row, program, None))
                else:
                    row.update(final='', failure='budget_exhausted')
                    program.close()
                continue
            cost.update(sequences=n, input_tokens=size, calls=1)
            cost[req.stage] += 1
            row['requests'].append(dict(stage=req.stage, input_tokens=size, sequences=n, max_tokens=req.max_tokens))
            key = req.stage + '-' + digest(json.dumps([strings, req.max_tokens, req.choices],
                                                       ensure_ascii=False).encode())
            cached = journal.execute('SELECT reply,tokens,chunk FROM cache WHERE k=?', (key,)).fetchone()
            if cached is not None:
                if cached[2] < offset or key in served:
                    feed(row, program, key, cached[:2])
                    continue
                assert cached[2] == offset
                replay[key] = cached[:2]
            groups[req.stage, req.max_tokens, n, tuple(req.choices)][key] = (req, size)
            waiting[key].append((row, program))

        for signature, group in groups.items():
            items = sorted(group.items(), key=lambda item: (item[1][1], item[0]))
            for z in range(0, len(items), 2):
                block = items[z:z + 2]
                if all(key in replay for key, _ in block):
                    results = [replay[key] for key, _ in block]
                else:
                    assert not any(key in replay for key, _ in block)
                    results = generate([job[0] for _, job in block])
                    for (key, _), pair in zip(block, results, strict=True):
                        journal.execute('INSERT INTO cache VALUES(?,?,?,?)', (key, *pair, offset))
                for (key, _), pair in zip(block, results, strict=True):
                    for row, program in waiting.pop(key):
                        feed(row, program, key, pair)
                    served.add(key)
                if z % 40 == 0:
                    journal.commit()
                if (z + 2) % 100 == 0 or z + 2 >= len(items):
                    log('EAIR', offset, signature[0], min(z + 2, len(items)), len(items))
            journal.commit()
    assert not waiting
    return output


def validate(rows, cases, texts):
    assert len(rows) == 3 * len(cases)
    for j, row in enumerate(rows):
        c, i = cases[j // 3], j % 3
        assert (row['c'], row['i'], row['question']) == (c['case_id'], i, c['questions'][i])
        assert isinstance(row['final'], str)
        assert row['failure'] or (row['final'] and len(row['trace']) == len(row['state']['plan']) > 0)
        hidden = {texts[x] for x in c['hidden']}
        for step in row['trace']:
            assert 'phase1' not in step and 'strict_anchor' not in step
            assert not hidden.intersection(step['retrieved'])
        cost = row['cost']
        assert cost['root'] == cost['plan'] == 1
        assert [r['stage'] for r in row['requests'][:2]] == ['root', 'plan']
        assert cost['calls'] == len(row['requests'])
        for metric, limit in zip(('sequences', 'input_tokens', 'output_tokens'), BUDGET):
            assert cost[metric] == sum(x[metric] for x in row['requests']) <= limit


def main():
    import torch
    import transformers
    from runtime_p1 import RunnerModel, EairPipeline, MAX_SEQUENCES, MAX_INPUT, MAX_OUTPUT

    if not __debug__:
        raise ValueError('Safety checks require Python without -O')
    assert (MAX_SEQUENCES, MAX_INPUT, MAX_OUTPUT) == BUDGET
    job = Path(os.environ['JOB'])
    smoke = os.environ.get('SMOKE', '0')
    if smoke not in {'0', '1'}:
        raise ValueError('SMOKE must be 0 or 1')
    name, sha, texts, cases = load_inputs(job / 'test_inputs.json', smoke == '1')
    seven = Path(os.environ['SEVEN']).resolve()
    retriever = Path(os.environ['CONTRIEVER']).resolve()
    sources = [HERE / 'plain.py', HERE / 'run.sh', FRONT / 'runtime_p1.py',
               *(FRONT / 'EAIR').glob('*.py'), *(FRONT / 'EAIR' / 'prompt').glob('*.json')]
    assert len(sources) >= 9
    limit = 20480
    signature = dict(method='EAIR', split=name, inputs=sha, seed=42, precision='bf16',
                     batch=2, limit_mib=limit, budget=list(BUDGET), reader=model_signature(seven),
                     retriever=model_signature(retriever), torch=str(torch.__version__),
                     transformers=transformers.__version__,
                     sources={str(p.relative_to(HERE.parent)): digest(p.read_bytes()) for p in sources})
    verify_run(job, signature)
    work = job / 'eair_cache'
    work.mkdir(exist_ok=True)
    journal = sqlite3.connect(work / 'bf16.sqlite3', timeout=30)
    journal.execute('CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, reply TEXT, tokens INTEGER, chunk INTEGER)')
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.manual_seed(42)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1., limit * 2**20 / total))
    log(name, len(cases), len(texts), 'free MiB', free // 2**20, 'reader', seven)
    pipe = EairPipeline(retriever, texts)
    setup_pipeline(pipe, texts)
    engine = RunnerModel(seven, 42, 'bf16', limit)
    tok = engine.tokenizer
    eos = engine.model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    assert tok.eos_token_id in eos and tok.pad_token_id is not None and tok.padding_side == 'left'
    log('reader ready', engine.model.config.model_type, tok.pad_token_id, eos)
    started = time.monotonic()
    physical = Counter()

    def generate(requests):
        try:
            pairs = list(engine.generate_eair(requests))
            physical.update(batches=1, calls=len(requests), sequences=sum(len(r.messages) for r in requests),
                            output_tokens=sum(t for _, t in pairs))
            return pairs
        except torch.cuda.OutOfMemoryError:
            if len(requests) == 1:
                raise
        physical['split_oom'] += 1
        gc.collect()
        torch.cuda.empty_cache()
        return generate(requests[:1]) + generate(requests[1:])

    output = []
    while len(output) < 3 * len(cases):
        n = len(output) // 3
        chunk = cases[n:n + (30 if n == 0 else 330)]
        dst = work / f'b{n:04}.json'
        if dst.exists():
            rows = json.loads(dst.read_text())
            validate(rows, chunk, texts)
        else:
            rows = run_batch(chunk, n, pipe, engine, generate, journal)
            validate(rows, chunk, texts)
            save(dst, rows)
        output.extend(rows)
        progress = dict(completed=len(output) // 3, total=len(cases), failed=sum(bool(r['failure']) for r in output),
                        current_run_physical=dict(physical), current_run_seconds=round(time.monotonic() - started, 2),
                        peak_mib=torch.cuda.max_memory_reserved() // 2**20)
        save(job / 'progress.json', progress)
        log('EAIR', name, progress)
    journal.close()
    validate(output, cases, texts)
    save(job / 'outputs.json', output)
    log('EAIR complete', name, len(output), 'wordings')


if __name__ == '__main__':
    main()
