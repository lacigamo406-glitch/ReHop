"""Run from the repository root with python -m rehop."""
import argparse
import json
from pathlib import Path
from . import report, assets, efficiency, prepare, runner, score


def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O. The frozen engine requires assertions.')
    parser = argparse.ArgumentParser(prog='python -m rehop', description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('work'))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Verify EAIR and build both label-free input files')
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--eair', type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--aliases', type=Path, help='Existing frozen aliases.json')
    source.add_argument('--alias-archive', type=Path, help='Original Wikidata5M alias tar.gz')
    p = sub.add_parser('install-adapters', help='Verify and install the three frozen selector adapters')
    p.add_argument('--archive', type=Path, required=True)
    p = sub.add_parser('verify-data', help='Check 1,000 training steps against CF-9k and both evaluation splits')
    p.add_argument('--dataset', type=Path, required=True)
    sub.add_parser('report', help='Aggregate archived counts across selector seeds')
    sub.add_parser('doctor', help='Report local assets, including missing optional ones')
    sub.add_parser('samples', help='Rebuild efficiency samples and verify all 14 entries')
    p = sub.add_parser('fetch', help='Download only the requested pinned models')
    p.add_argument('keys', nargs='+', choices=[*assets.MODELS,'spacy'])
    p = sub.add_parser('score', help='Score one or more runs and optionally compare paired cases')
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', choices=score.SPLITS, required=True)
    p.add_argument('--predictions', nargs='+', type=Path, required=True)
    p.add_argument('--baseline', type=Path)
    for method in ('train','run','benchmark'):
        p = sub.add_parser(method)
        p.add_argument('--gpu', default='0')
        if method == 'benchmark':
            p.set_defaults(seed=42, mode='full', reader='qwen', retrained=False)
        else:
            p.add_argument('--seed', type=int, choices=assets.SEEDS, default=42)
        if method != 'train':
            p.add_argument('--split', choices=score.SPLITS, required=True)
            p.add_argument('--dry-run', action='store_true')
        if method == 'run':
            p.add_argument('--mode', choices=runner.MODES, default='full')
            p.add_argument('--reader', choices=assets.READERS, default='qwen')
            p.add_argument('--retrained', action='store_true', help='Use the local epoch 2 adapter')
    args = parser.parse_args()
    w = args.work.resolve()
    c = args.command
    if c == 'prepare':
        result = prepare.prepare(w, args.dataset, args.eair, args.aliases, args.alias_archive)
    elif c == 'install-adapters':
        from .adapters import install
        result = install(w, args.archive)
    elif c == 'verify-data':
        result = assets.verify_sources(args.dataset)
    elif c == 'report':
        result = report.summary()
    elif c == 'doctor':
        result = assets.doctor(w)
    elif c == 'fetch':
        result = assets.fetch(w, args.keys)
    elif c == 'samples':
        result = efficiency.materialize(w)
    elif c == 'score':
        result = score.evaluate(args.dataset, args.split, args.predictions, args.baseline)
    elif c == 'train':
        result = runner.train(w, args.seed, args.gpu)
    else:
        result = runner.launch(w, args)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
