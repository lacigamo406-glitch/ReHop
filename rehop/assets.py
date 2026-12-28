"""Offline checks and explicit, opt-in fetching of pinned external model files."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
from .prepare import ROOT, MANIFESTS, TRAIN_SHA, digest, manifest, verify_engine
from .score import check, SPLITS

SEEDS = (42, 17, 123)
READERS = ('qwen', 'llama', 'qwen14')
MODELS = json.loads((MANIFESTS/'dual.json').read_text())
MODELS['qwen14'] = json.loads((MANIFESTS/'qwen14.json').read_text())


def verify_training():
    p = ROOT/'resources/phase1_sft.jsonl'
    check(digest(p) == TRAIN_SHA, 'Training file mismatch')
    system = json.loads((ROOT/'engine/front/system.json').read_text())
    counts = Counter()
    for i, line in enumerate(p.read_text().splitlines(), 1):
        messages = json.loads(line)['messages']
        check(messages[0] == system and [m['role'] for m in messages] ==
              ['system', 'user', 'assistant'], f'Bad prompt at line {i}')
        state, label = (json.loads(m['content']) for m in messages[1:])
        act = label['action']
        counts[act] += 1
        if act == 'DEFER':
            check(set(label) == {'action'}, f'Unexpected target at line {i}')
        else:
            check(label['fact_id'] in {f['id'] for f in state['candidate_facts']},
                  f'Unknown candidate at line {i}')
            check((act == 'ANSWER') == (state['hop_index'] == len(state['relation_plan'])),
                  f'Wrong action position at line {i}')
    check(counts == dict(ANSWER=250, BIND=450, DEFER=300), 'Action mix mismatch')
    return dict(counts)


def verify_model(work, key):
    folder = work/'models'/key
    for name, (length, expected) in MODELS[key]['files'].items():
        path = folder/name
        check(path.stat().st_size == length and digest(path, git=len(expected)==40) == expected,
              f'Unexpected revision for {key}/{name}')
    if key == 'bge':
        check(digest(folder/'model.onnx') == MODELS[key]['files']['onnx/model.onnx'][1],
              'Missing flat ONNX model')
    return MODELS[key]['rev']


def spacy_files():
    return {n:s for n,s in manifest('assets.sha256').items() if n.startswith('models/')}


def verify_nlp(work):
    for name, sha in spacy_files().items():
        check(digest(work/name) == sha, f'Unexpected spaCy file {name}')


def fetch(work, keys):
    # Invoked only by "fetch". Never download a gated model as a side effect.
    from huggingface_hub import hf_hub_download
    for key in keys:
        if key == 'spacy':
            spec = importlib.util.find_spec('en_core_web_sm')
            check(spec is not None, 'Install en_core_web_sm 3.8.0 first')
            package = Path(spec.origin).parent
            for name, sha in spacy_files().items():
                source = package/Path(name).relative_to('models/en_core_web_sm')
                check(digest(source) == sha, f'Wrong spaCy package file {source.name}')
                dest = work/name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(source, dest)
            verify_nlp(work)
            continue
        model = MODELS[key]
        folder = work/'models'/key
        for filename in model['files']:
            hf_hub_download(repo_id=model['id'], filename=filename,
                            revision=model['rev'], local_dir=folder)
        if key == 'bge' and not (folder/'model.onnx').exists():
            (folder/'model.onnx').symlink_to('onnx/model.onnx')
        verify_model(work, key)
    return dict(verified=keys)


def check_adapter(folder, seed, original):
    hashes = {}
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        path = folder/name
        check(path.stat().st_size > 0, f'Empty adapter file {name}')
        hashes[name] = digest(path)
        if original:
            item = f'adapters/{seed}/{name}'
            allowed = {manifest('assets.sha256')[item]}
            if name == 'adapter_config.json':
                allowed.add(manifest('adapters.sha256')[item])
            check(hashes[name] in allowed, f'Adapter does not match original seed {seed}')
    cfg = json.loads((folder/'adapter_config.json').read_text())
    check(cfg['peft_type'] == 'LORA' and cfg['r'] == 8 and cfg['lora_alpha'] == 16 and
          set(cfg['target_modules']) == {'q_proj','k_proj','v_proj','o_proj'}, 'Unexpected adapter')
    return hashes


def doctor(work):
    result = dict(bundled=verify_engine(ROOT/'engine', partial=True), training=verify_training())
    def status(name, call):
        try:
            call()
            result[name] = 'verified'
        except (ValueError, OSError, KeyError) as exc:
            result[name] = str(exc)
    status('engine', lambda: verify_engine(work/'engine'))
    for split, spec in SPLITS.items():
        status(split, lambda: check(digest(work/'inputs'/f'{split}.json') == spec[-1], 'Mismatched input'))
    for key in MODELS:
        status(key, lambda: verify_model(work, key))
    status('spacy', lambda: verify_nlp(work))
    for seed in SEEDS:
        status(f'original-{seed}', lambda: check_adapter(work/'adapters'/str(seed), seed, True))
    return result

CF9K_SHA = '12279f855526a1be82ef32454d139a3bff1dc497f4be4963a2697ecd8c2de999'


def verify_sources(dataset):
    """Check exact source questions. This does not certify semantic disjointness."""
    import csv
    from .score import raw_cases, checked_json
    verify_training()
    folder = dataset/'datasets' if (dataset/'datasets').is_dir() else dataset
    raw = checked_json(folder/'MQuAKE-Remastered-CF-9k.json', CF9K_SHA)
    questions = {r['case_id']: r['questions'] for r in raw}
    evaluation = {q for s in SPLITS for r in raw_cases(dataset, s) for q in r['questions']}
    cases = set()
    with (ROOT/'resources/training_sources.csv').open() as ids, (ROOT/'resources/phase1_sft.jsonl').open() as data:
        for i, (item, line) in enumerate(zip(csv.DictReader(ids), data, strict=True)):
            state = json.loads(json.loads(line)['messages'][1]['content'])
            q = state['original_question']
            cid = int(item['case_id'])
            check(int(item['row']) == i and int(item['hop']) == state['hop_index'], 'Wrong row')
            check(questions[cid][int(item['wording'])] == q, f'Unmatched question at row {i}')
            check(q not in evaluation, f'Exact evaluation question in training at row {i}')
            cases.add(cid)
    check(len(cases) == 780, 'Unexpected training source coverage')
    return dict(steps=1000, source_cases=len(cases), identical_eval_questions=0)
