"""Frozen CF-RM and T-RM metrics. A group joins all cases sharing edit keys."""
import hashlib
import json
from pathlib import Path
import numpy as np

SPLITS = {
    'cf': (3000, 892, 'CF-3k',
           'c22e600df67e72d899dfb6e29c2ae639b8fe278682806744de336f6f8f1a34a1',
           '7a06997c05e27e6f8ae55beecc1dc48f28a48fa402a3a2b517cdb90c936d549b'),
    'trm': (1864, 96, 'T',
            '0947f0aba7849413fce0433e4a82d9c6cefa32aaf71b1bee2eadf900adbe429e',
            '89ccc8f0fa95dbce952ee3240b053476a7bcc620c28d18c476970cde95b378cf'),
}
METRICS = ('SCA', 'LCA', 'QAcc')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def checked_json(path, expected):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, f'SHA-256 mismatch: {path}')
    return json.loads(raw)


def norm(value):
    return ' '.join((value or '').casefold().split()).rstrip('.')


def groups(rows):
    """Match paired.py, including union order and transitive links through other cases."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for s, p, _ in row['orig']['edit_triples']:
            j = seen.setdefault((s, p), i)
            parent[root(i)] = root(j)
    return np.unique([root(i) for i in range(len(rows))], return_inverse=True)[1]


def intervals(values, group):
    """Percentile bounds for percentages or paired percentage-point differences."""
    labels = np.unique(group, return_inverse=True)[1]
    sizes = np.bincount(labels)
    sums = np.zeros((len(sizes), values.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, values)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(40):
        ids = rng.integers(len(sizes), size=(100, len(sizes)))
        draws.append(sums[ids].sum(1) / sizes[ids].sum(1)[:, None])
    return np.percentile(np.concatenate(draws) * 100, [2.5, 97.5], axis=0).T.round(3).tolist()


def match(predictions, accepted):
    check(len(predictions) == 3*len(accepted), 'Missing predictions')
    return np.asarray([bool(v and v in accepted[i // 3]) for i, v in enumerate(predictions)],
                      dtype=np.int8).reshape(-1, 3)


def metrics(hits):
    return np.column_stack([hits.min(axis=1), hits.max(axis=1), hits.mean(axis=1)])


def percent(values):
    return dict(zip(METRICS, (values * 100).round(4).tolist(), strict=True))


def confidence(values, group):
    return dict(zip(METRICS, intervals(values, group), strict=True))


def tally(hits, group):
    values = metrics(hits)
    return dict(percent=percent(values.mean(axis=0)), CI95_shared_edits_pct=confidence(values, group),
                correct=dict(SCA=int(hits.min(1).sum()), LCA=int(hits.max(1).sum()), QAcc=int(hits.sum())))


def compare(hits, baseline, group):
    # Average only over the seed axis. All answers remain paired by question.
    differences = np.stack([metrics(x) - metrics(baseline) for x in hits])
    d = differences.mean(axis=0)
    counts = []
    for x in hits:
        deltas = (x.min(1) - baseline.min(1), x.max(1) - baseline.max(1), x - baseline)
        counts.append([[int(np.sum(v > 0)), int(np.sum(v < 0))] for v in deltas])
    totals = np.asarray(counts)
    counts = totals[0].tolist() if len(hits) == 1 else totals.mean(axis=0).round(4).tolist()
    bounds = intervals(d, group)
    return {k: dict(delta_pp=round(float(d[:, j].mean() * 100), 4),
                    CI95_shared_edits_pp=bounds[j], rescued=counts[j][0], harmed=counts[j][1])
            for j, k in enumerate(METRICS)}


def raw_cases(dataset, split):
    folder = Path(dataset)
    if (folder / 'datasets').is_dir():
        folder = folder / 'datasets'
    n, _, label, sha, _ = SPLITS[split]
    rows = checked_json(folder / f'MQuAKE-Remastered-{label}.json', sha)
    check(len(rows) == n == len({r['case_id'] for r in rows}), 'Invalid case IDs')
    return rows


def predictions(rows, data):
    check(len(data) == 3*len(rows), 'Expect exactly three predictions per case')
    values = []
    for j, result in enumerate(data):
        case, i = rows[j//3], j % 3
        check(type(result['c']) is type(case['case_id']) and result['c'] == case['case_id']
              and type(result['i']) is int and result['i'] == i,
              f'Wrong case or wording at record {j}')
        if 'question' in result:
            check(result['question'] == case['questions'][i], f'Question mismatch at {j}')
        v = result['final']
        check(isinstance(v, str) or v is None, f'Invalid prediction at {j}')
        failed = result.get('failure') or result.get('stop') == 'failure'
        values.append('' if failed else norm(v))
    check(any(values), 'No usable predictions')
    return values


def evaluate(dataset, split, paths, baseline=None):
    rows = raw_cases(dataset, split)
    group = groups(rows)
    check(len(set(group)) == SPLITS[split][1], 'Shared edit groups disagree')
    accepted = [{norm(a) for a in [r['new_answer'], *r['new_answer_alias']]} - {''} for r in rows]
    def load(p):
        raw = Path(p).read_bytes()
        values = predictions(rows, json.loads(raw))
        return match(values, accepted), dict(sha256=hashlib.sha256(raw).hexdigest(),
                                            failed_or_empty=values.count(''))
    runs = []
    hits = []
    check(len(set(map(lambda p: Path(p).resolve(), paths))) == len(paths), 'Repeated path')
    for path in paths:
        x, meta = load(path)
        hits.append(x)
        runs.append(dict(name=Path(path).parent.name, **meta, **tally(x, group)))
    result = dict(split=split, cases=len(rows), clusters=len(set(group)), runs=runs)
    if len(hits) > 1:
        values = np.stack([metrics(x) for x in hits])
        result.update(mean_pct=percent(values.mean((0, 1))),
                      sd_pct=percent(values.mean(1).std(0, ddof=1)),
                      CI95_shared_edits_pct=confidence(values.mean(0), group))
    if baseline:
        ref, meta = load(baseline)
        result['baseline'] = dict(**meta, **tally(ref, group))
        result['paired'] = compare(hits, ref, group)
        for run, x in zip(runs, hits, strict=True):
            run['paired'] = compare([x], ref, group)
    return result
