"""Clean, per-run launchers. No result archive or reference answers are loaded."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .assets import check_adapter, verify_training, verify_model, verify_nlp
from .prepare import ROOT, ENGINE_SHA, digest, verify_engine
from .score import SPLITS, check, predictions

MODES = ('full', 'no_anchor', 'no_selector', 'no_graph', 'no_suffix', 'no_repair', 'no_both', 'eair')
CUSTOM = ('no_graph', 'no_suffix', 'no_both')


def plan(mode, reader, split, seed):
    check(mode in MODES, 'Unknown method')
    if mode == 'eair':
        check(reader != 'qwen14', 'The frozen EAIR control here has a 20 GiB cap. Use the separate 14B control.')
    selector = mode not in ('no_selector', 'no_both', 'eair')
    graph = mode not in ('no_graph', 'no_repair', 'no_both', 'eair')
    suffix = mode not in ('no_suffix', 'no_repair', 'no_both', 'eair')
    return dict(mode=mode, reader=reader, split=split, precision='bf16', reader_seed=42,
                adapter_seed=seed if selector else None, anchor=mode not in ('no_anchor','eair'),
                selector=selector, graph=graph, local_repair=suffix, suffix_trial=suffix,
                terminal_search=suffix, terminal_guard=mode!='eair',
                subject_review=mode not in ('eair','no_anchor'), src=ENGINE_SHA,
                cases=SPLITS[split][0], inputs=SPLITS[split][-1])


def stages(mode):
    if mode == 'eair':
        return [('eair', 'eair/plain.py')]
    jobs = [('front','front/run.py')]
    if mode == 'no_repair':
        return jobs + [('endpoint','ablations/no_dtpj.py')]
    if mode in CUSTOM:
        jobs.append(('cpu','ablations/prepare_routes.py'))
    else:
        jobs.append(('cpu','post/post_cpu.py','full_only'))
    if mode in ('no_suffix','no_both'):
        return jobs + [('endpoint','ablations/endpoint_worker.py')]
    return jobs + [('post','post/post_gpu.py','full_only')]


def environment(work, gpu):
    env = os.environ.copy()
    for key in ('PYTHONOPTIMIZE','PYTHONHOME','PYTHONPATH','ADAPTER','RUN_INPUTS','RUN_ALIAS','ABLATION'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=gpu, REHOP_ENGINE=str(work/'engine'), RUN_MODELS=str(work/'models'),
               SMALL=str(work/'models/small'), CONTRIEVER=str(work/'models/contriever'),
               HF_HUB_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1', PYTHONHASHSEED='0',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    return env


def train(work, seed, gpu):
    verify_training()
    verify_model(work, 'small')
    job = work/'training'/str(seed)
    job.mkdir(exist_ok=False, parents=True)
    env = environment(work, gpu)
    env.update(SELECTOR_SEED=str(seed), MICRO='4', OUT=str(job/'adapter'))
    subprocess.run([sys.executable, '-Bu', ROOT/'training/train.py'], cwd=job, env=env, check=True)
    adapter = job/'adapter/epoch_2'
    return dict(seed=seed, path=str(adapter), hashes=check_adapter(adapter, seed, False))


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')
    tmp.replace(path)


def launch(work, args):
    cfg = plan(args.mode, args.reader, args.split, args.seed)
    mode, reader = args.mode, args.reader
    check(not args.retrained or cfg['selector'], 'This mode uses no adapter')
    steps = stages(mode)
    if args.command == 'benchmark':
        check(reader == 'qwen' and args.seed == 42 and mode == 'full' and not args.retrained,
              'Benchmark requires the original Qwen-7B seed 42 run')
        steps = [('profile','benchmark/measure.py')]
    if args.dry_run:
        return dict(configuration=cfg, stages=steps, retrained=args.retrained)
    verify_engine(work/'engine')
    inp = work/'inputs'/f'{args.split}.json'
    check(digest(inp) == cfg['inputs'], 'Input hash mismatch')
    keys = [reader, 'contriever']
    if cfg['graph'] or cfg['local_repair']:
        verify_nlp(work)
        keys.append('bge')
    if cfg['selector']:
        keys.append('small')
    cfg['models'] = {k:verify_model(work, k) for k in keys}
    env = environment(work, args.gpu)
    if cfg['selector']:
        seed = str(args.seed)
        folder = work/'training'/seed/'adapter/epoch_2' if args.retrained else work/'adapters'/seed
        cfg['adapter'] = check_adapter(folder, args.seed, not args.retrained)
        cfg['adapter_source'] = 'retrained' if args.retrained else 'original'
        env['ADAPTER'] = str(folder)
    name = f'{reader}_{mode}_{args.split}'
    if cfg['selector']:
        name += f"_{args.seed}_{cfg['adapter_source']}"
    if args.command == 'benchmark':
        from .efficiency import materialize
        materialize(work)
        job = work/'bench'/'runs'/name
    else:
        job = work/'runs'/name
    job.mkdir(exist_ok=False, parents=True)
    if args.command != 'benchmark':
        shutil.copyfile(inp, job/'test_inputs.json')
    dump(job/'trial.json', cfg)
    env.update(JOB=str(job), SPLIT=args.split, SEVEN=str(work/'models'/reader),
               SMOKE='0', NO_POLICY=str(int(not cfg['selector'])), NO_ANCHOR=str(int(not cfg['anchor'])),
               FRONT_MIB='34816' if reader=='qwen14' else '21504',
               POST_GPU_MIB='32768' if reader=='qwen14' else '21000',
               FRONT_BATCH='2', FRONT_CHUNK='30', TRIE_BATCH='3',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if mode == 'no_repair':
        env['ABLATION'] = 'no_dtpj'
    if mode == 'eair':
        env['RUN_INPUTS'] = str(job/'test_inputs.json')
    print('Run directory',job, file=sys.stderr, flush=True)
    for stage, script, *extra in steps:
        root = ROOT if script.startswith(('ablations/','benchmark/')) else work/'engine'
        start = time.monotonic()
        variables = dict(env, CUDA_VISIBLE_DEVICES='') if stage == 'cpu' else env
        with (job/'run.log').open('a') as log:
            ret = subprocess.run([sys.executable,'-Bu',root/script,*extra],
                cwd=job, env=variables, stdout=log, stderr=subprocess.STDOUT)
        with (job/'times.jsonl').open('a') as f:
            print(json.dumps(dict(stage=stage, seconds=time.monotonic()-start, exit=ret.returncode)), file=f)
        check(ret.returncode == 0, f'{stage} failed. See {job}/run.log')
        if stage == 'front':
            progress = json.loads((job/'front_progress.json').read_text())
            check(progress['completed'] == progress['total'] == cfg['cases']
                  and sum(progress['errors'].values()) < 3*cfg['cases'], 'Incomplete front')
            cfg['front'] = digest(job/'front.json')
            dump(job/'trial.json', cfg)
    cases = json.loads((job/'test_inputs.json').read_text())['cases']
    path = job/'outputs.json'
    values = predictions(cases, json.loads(path.read_bytes()))
    info = dict(cases=len(cases), wordings=len(values), failed_or_empty=values.count(''),
                output_sha=digest(path))
    dump(job/'done.json', info)
    return dict(job=str(job), **info)
