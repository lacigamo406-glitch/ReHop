"""BF16 stepwise evidence decisions for one dataset, reader, adapter and ablation.

The parent launcher sets CUDA_VISIBLE_DEVICES. All run-specific files are in JOB.
Each trial has a private exact-request journal and atomic case chunk snapshots.
"""
import copy
import fcntl
import functools
import gc
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'pkg'))
from runtime_p1 import RunnerModel, render, load_tokenizer
from scoped_runtime import ScopedPipeline
from controller import Memory
from policy_a import Coordinator
from reader import LIMITS

INPUTS = {
    '7a06997c05e27e6f8ae55beecc1dc48f28a48fa402a3a2b517cdb90c936d549b': ('CF-RM', 3000, 2791, 1406),
    '89ccc8f0fa95dbce952ee3240b053476a7bcc620c28d18c476970cde95b378cf': ('T-RM', 1864, 96, 1),
}


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def dump(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare_inputs(path):
    fingerprint = file_hash(path)
    if fingerprint not in INPUTS:
        raise ValueError('Unexpected input file. Require the original label-free CF-RM or T-RM input.')
    dataset, n, nf, nh = INPUTS[fingerprint]
    os.environ.update(RUN_INPUTS=str(path), RUN_ALIAS=str(HERE/'aliases.json'))
    import setup_data as sd
    assert set(sd.info) == {'facts', 'cases'}
    assert len(sd.cases) == len(sd.info['cases']) == n and len(sd.rec) == nf
    assert sum(len(r['hidden']) for r in sd.info['cases']) == nh
    for case in sd.info['cases']:
        assert set(case) == {'case_id', 'questions', 'hidden'} and len(case['questions']) == 3
        assert len(set(case['hidden'])) == len(case['hidden'])
        assert all(0 <= i < nf for i in case['hidden'])
    sd.mem = Memory(sd.info['facts'], load(HERE/'aliases.json')['aliases'])
    sd.texts = list(sd.rec)
    sd.all_ids = tuple(range(nf))
    sd.objects, sd.statements = defaultdict(set), defaultdict(list)
    assert sd.texts == list(sd.mem.text)
    for text, (s, p, o, name, prompt, val) in zip(sd.texts, sd.info['facts'], strict=True):
        assert text == prompt.format(name) + ' ' + val
        sd.objects[text].add(val)
        sd.statements[text].append(((s, p, o), prompt.format(name), val))
    return sd, dataset, fingerprint


def visible(sd, hidden):
    hidden = frozenset(hidden)
    if not hidden:
        return sd.all_ids, sd.allowed, sd.anchor, sd.mem.view(hidden)
    ids = tuple(i for i in sd.all_ids if i not in hidden)
    allowed = sd.allowed.copy()
    anchor = copy.copy(sd.anchor)
    anchor.by_subject = sd.anchor.by_subject.copy()
    for i in hidden:
        s, p, o = sd.info['facts'][i][:3]
        assert allowed.pop((s, p)) == {o}
        anchor.by_subject[s] = [j for j in anchor.by_subject[s] if j != i]
        if not anchor.by_subject[s]:
            del anchor.by_subject[s]
    return ids, allowed, anchor, sd.mem.view(hidden)


def configure_pipe(pipe, sd, policy):
    pipe.recovery_bank = load(HERE/'features.json')['bank']
    pipe.recovery_model = Coordinator(None)
    pipe.select_evidence = policy
    pipe.system = load(HERE/'system.json')
    pipe.objects = sd.objects

    @functools.lru_cache(4096)
    def pattern(entity):
        name = pipe.utils.normalize_entity_text(entity)
        return re.compile(r'\b' + re.escape(name) + r'\b') if name else None

    lower = {s: s.lower() for s in sd.texts}
    def contains(entity, text):
        p = pattern(entity)
        return bool(p and p.search(lower[text]))
    pipe.utils.entity_in_text = contains


class Engines:
    def __init__(self, cfg, sd):
        import torch
        self.torch = torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('A BF16 CUDA device is required')
        torch.manual_seed(42)
        torch.cuda.set_per_process_memory_fraction(
            min(cfg['mib'] * 2**20 / torch.cuda.get_device_properties(0).total_memory, 1.), 0)
        log('device', torch.cuda.get_device_name(), 'torch', torch.__version__, 'cap MiB', cfg['mib'])
        self.pipe = ScopedPipeline(cfg['CONTRIEVER'], sd.rec)
        configure_pipe(self.pipe, sd, cfg['policy'])
        self.reader = RunnerModel(cfg['SEVEN'], 42, 'bf16', cfg['mib'])
        log('reader loaded', self.reader.model.config.model_type, 'EOS',
            self.reader.model.generation_config.eos_token_id, 'pad', self.reader.tokenizer.pad_token_id)
        if cfg['policy']:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            self.small_tok = load_tokenizer(cfg['SMALL'])
            small = AutoModelForCausalLM.from_pretrained(
                cfg['SMALL'], torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa')
            self.policy = PeftModel.from_pretrained(
                small, cfg['ADAPTER'], is_trainable=False, local_files_only=True).cuda().eval()
            log('adapter loaded', cfg['adapter_hash'])
        log('ready, peak reserved MiB', torch.cuda.max_memory_reserved() // 2**20)

    def render(self, request):
        tok = self.small_tok if request.stage == 'phase1' else self.reader.tokenizer
        texts = [render(tok, msg) for msg in request.messages]
        size = sum(len(tok.encode(text, add_special_tokens=False)) for text in texts)
        return texts, size

    def _generate(self, jobs):
        if jobs[0][0].stage != 'phase1':
            return list(self.reader.generate_eair([j[0] for j in jobs]))
        tk = self.small_tok
        x = tk([j[1][0] for j in jobs], padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with self.torch.inference_mode():
            y = self.policy.generate(**x, do_sample=False, num_beams=1, max_new_tokens=32,
                                     pad_token_id=tk.pad_token_id, repetition_penalty=1.,
                                     temperature=1., top_p=1., top_k=50, use_cache=True)
        results = []
        for tokens in y[:, x.input_ids.size(1):].tolist():
            n = tokens.index(tk.eos_token_id) if tk.eos_token_id in tokens else len(tokens)
            results.append((tk.decode(tokens[:n], skip_special_tokens=False), min(n + 1, len(tokens))))
        return results

    def generate(self, jobs):
        try:
            return self._generate(jobs)
        except self.torch.cuda.OutOfMemoryError:
            if len(jobs) == 1:
                raise
        gc.collect()
        self.torch.cuda.empty_cache()
        log('splitting batch on OOM', len(jobs))
        mid = len(jobs) // 2
        return self.generate(jobs[:mid]) + self.generate(jobs[mid:])


def validate(rows, group, sd, cfg):
    for case, source in zip(rows, group, strict=True):
        assert source['case_id'] == case['case_id']
        hidden = {sd.texts[i] for i in source['hidden']}
        for item, q in zip(case['questions'], source['questions'], strict=True):
            assert q == item['question']
            m = item['methods']['v4']
            assert m['failure'] or len(m['trace']) == len(m['state']['plan']) > 0
            assert all(0 <= m['cost'][k] <= cap for k, cap in LIMITS.items())
            assert m['cost']['calls'] == len(m['requests'])
            assert sum(x['output_tokens'] for x in m['requests']) == m['cost']['output_tokens']
            assert cfg['policy'] or not m['cost'].get('phase1')
            assert cfg['anchor'] or not m['cost'].get('anchor_verify')
            for step in m['trace']:
                assert len(step['retrieved']) <= 8 and not hidden.intersection(step['retrieved'])
                assert cfg['anchor'] or not {'subject_check', 'strict_anchor'}.intersection(step)
                for field in ('recovery', 'subject_check'):
                    event = step.get(field, {})
                    assert not hidden.intersection(event.get('support', ()))
                    assert not hidden.intersection(event.get('prior_retrieved', ()))
                sd.mem.view(source['hidden']).bound_fact(step)


def schedule(group, sd, engines, journal, cfg):
    """Coalesce identical requests only after charging each wording separately."""
    pipe = engines.pipe
    rows, todo = [], []
    pending, waiting = {}, defaultdict(list)
    physical = Counter()
    for case in group:
        ids, allowed, anchor, view = visible(sd, case['hidden'])
        row = dict(case_id=case['case_id'], questions=[])
        rows.append(row)
        for q in case['questions']:
            m = dict(trace=[], state={}, cost=Counter(), requests=[], adapter='v4' if cfg['policy'] else None)
            row['questions'].append(dict(question=q, methods={'v4': m}))
            g = pipe.reason(q, ids, m['trace'], allowed=allowed, anchor=anchor if cfg['anchor'] else None,
                            statements=sd.statements, state=m['state'], subject_view=view)
            todo.append((m, g, None))

    def feed(m, g, key, result):
        txt, n = result
        m['cost']['output_tokens'] += n
        m['requests'].append(dict(key=key, output_tokens=n, response=txt))
        todo.append((m, g, txt))

    while todo:
        while todo:
            m, g, reply = todo.pop()
            try:
                req = g.send(reply)
            except StopIteration as end:
                m['answer'], m['failure'] = end.value
                continue
            strings, size = engines.render(req)
            n = len(strings)
            b = m['cost']
            if any(b[k] + delta > cap for (k, cap), delta in
                   zip(LIMITS.items(), (n, size, n * req.max_tokens), strict=True)):
                if req.optional:
                    todo.append((m, g, None))
                else:
                    g.close()
                    m.update(answer=None, failure='budget_exhausted')
                continue
            b.update(sequences=n, input_tokens=size, calls=1)
            b[req.stage] += 1
            key = req.stage + '-' + digest(json.dumps(
                [strings, req.max_tokens, req.choices], ensure_ascii=False).encode())
            cached = journal.execute('SELECT reply,tokens FROM cache WHERE k=?', (key,)).fetchone()
            if cached is not None:
                feed(m, g, key, cached)
                continue
            pending[key] = (req, strings, size)
            waiting[key].append((m, g))
        groups = defaultdict(list)
        for k, (req, strings, sz) in pending.items():
            groups[req.stage, req.max_tokens, len(strings), tuple(req.choices)].append((k, pending[k]))
        pending.clear()
        for signature, items in groups.items():
            items.sort(key=lambda x: (x[1][2], x[0]))
            batch = cfg['batch']
            for t in range(0, len(items), batch):
                portion = items[t:t+batch]
                results = engines.generate([x[1] for x in portion])
                physical['batches'] += 1
                for (key, (req, strings, size)), (txt, n) in zip(portion, results, strict=True):
                    assert isinstance(txt, str) and 0 <= n <= len(strings)*req.max_tokens
                    journal.execute('INSERT INTO cache VALUES (?,?,?)', (key, txt, n))
                    physical.update(sequences=len(strings), input_tokens=size, output_tokens=n, calls=1)
                    physical[req.stage] += 1
                    for m, g in waiting.pop(key):
                        feed(m, g, key, (txt, n))
                if t % (8 * batch) == 0:
                    journal.commit()
            journal.commit()
            if len(items) >= 40:
                log('stage', signature[0], 'new', len(items), 'physical batch count', physical['batches'])
    assert not waiting and not pending
    validate(rows, group, sd, cfg)
    return rows, physical


def file_manifest(directory):
    # Checkpoint identity includes the real paths of symlinks and the sizes and
    # modification times of model weights. Hash small configuration files too.
    out = {}
    for item in sorted(directory.iterdir()):
        if item.suffix not in {'.json', '.model', '.txt', '.safetensors', '.bin', '.jinja'}:
            continue
        s = item.stat()
        out[item.name] = [str(item.resolve()), s.st_size, s.st_mtime_ns,
                          file_hash(item) if s.st_size < 32_000_000 else None]
    if 'config.json' not in out or not any(k.endswith(('.safetensors', '.bin')) for k in out):
        raise ValueError(f'Incomplete local model directory {directory}')
    return out


def configuration(dataset, inputs):
    flags = {k: os.environ.get(k, '0') for k in ('NO_POLICY', 'NO_ANCHOR')}
    assert all(v in {'0', '1'} for v in flags.values())
    policy = flags['NO_POLICY'] == '0'
    cfg = dict(dataset=dataset, inputs=inputs, policy=policy, anchor=flags['NO_ANCHOR'] == '0',
               batch=int(os.environ.get('FRONT_BATCH', '2')),
               chunk=int(os.environ.get('FRONT_CHUNK', '30')),
               mib=int(os.environ.get('FRONT_MIB', '21504')), seed=42)
    assert 1 <= cfg['batch'] <= 32 and 1 <= cfg['chunk'] <= 512
    cfg['code'] = {str(p.relative_to(HERE)): file_hash(p) for p in sorted(HERE.rglob('*'))
                   if p.is_file() and p.suffix in {'.py', '.json', '.npz', '.npy'}}
    paths = ['SEVEN', 'CONTRIEVER']
    if policy:
        paths.append('SMALL')
        adapter = Path(os.environ['ADAPTER']).resolve(strict=True)
        cfg.update(ADAPTER=str(adapter), adapter_hash=file_hash(adapter/'adapter_model.safetensors'),
                   adapter_config=file_hash(adapter/'adapter_config.json'))
    cfg['models'] = {}
    for env in paths:
        p = Path(os.environ[env]).resolve(strict=True)
        cfg[env] = str(p)
        cfg['models'][env] = file_manifest(p)
    return cfg


def run(job, sd, cfg):
    work = job/'front_chunks'
    work.mkdir(exist_ok=True)
    with (work/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = work/'config.json'
        if manifest.exists():
            if load(manifest) != cfg:
                raise ValueError('Cannot reuse a different run. Use a clean JOB for a new configuration.')
        else:
            if (job/'front.json').exists() or set(work.iterdir()) != {work/'worker.lock'}:
                raise ValueError('Unrecognized front output or cache')
            dump(manifest, cfg)
        config_hash = file_hash(manifest)
        journal = sqlite3.connect(work/'requests.sqlite3', timeout=30)
        journal.execute('CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, reply TEXT, tokens INTEGER)')
        rows = []
        history, failures, logical = Counter(), Counter(), Counter()
        all_cases = sd.info['cases']
        log('start', cfg['dataset'], len(all_cases), 'policy', cfg['policy'], 'anchor', cfg['anchor'],
            'reader', cfg['SEVEN'], 'chunk', cfg['chunk'], 'batch', cfg['batch'])
        engines = None
        for start in range(0, len(all_cases), cfg['chunk']):
            group = all_cases[start:start+cfg['chunk']]
            path = work/f'b{start:04d}.json'
            if path.exists():
                record = load(path)
                assert record['config'] == config_hash
                batch = record['cases']
                validate(batch, group, sd, cfg)
            else:
                if engines is None:
                    engines = Engines(cfg, sd)
                tic = time.monotonic()
                batch, physical = schedule(group, sd, engines, journal, cfg)
                record = dict(cases=batch, config=config_hash, seconds=round(time.monotonic()-tic, 3),
                              physical=physical,
                              peak_mib=engines.torch.cuda.max_memory_reserved()//2**20)
                dump(path, record)
            rows.extend(batch)
            history.update(record['physical'])
            for c in batch:
                for q in c['questions']:
                    m = q['methods']['v4']
                    if m['failure']:
                        failures[m['failure']] += 1
                    logical.update(m['cost'])
            progress = dict(completed=len(rows), total=len(all_cases), errors=dict(failures),
                            cost=logical, physical=history, chunk_seconds=record['seconds'],
                            peak_mib=record['peak_mib'], updated=time.strftime('%F %T'))
            dump(job/'front_progress.json', progress)
            log('front', len(rows), '/', len(all_cases), 'errors', dict(failures),
                'chunk seconds', record['seconds'], 'peak MiB', record['peak_mib'])
        journal.close()
        assert len(rows) == len(all_cases)
        dump(job/'front.json', rows)
        log('complete', len(rows), file_hash(job/'front.json'))


if __name__ == '__main__':
    assert __debug__, 'Python -O disables evaluation safeguards'
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    job = Path(os.environ['JOB']).resolve(strict=True)
    sd, dataset, fingerprint = prepare_inputs(job/'test_inputs.json')
    cfg = configuration(dataset, fingerprint)
    run(job, sd, cfg)
