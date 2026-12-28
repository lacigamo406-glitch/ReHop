"""Validate counts and compute equal-seed means and sample standard deviations."""
from collections import defaultdict
import csv
import statistics
from .efficiency import DATA
from .score import check, METRICS


def summary():
    grouped = defaultdict(dict)
    with (DATA.parent/'runs.csv').open(encoding='utf8') as src:
        for row in csv.DictReader(src):
            key = (row['reader'], row['mode'], row['split'])
            seed = row['seed']
            check(seed not in grouped[key], f'Duplicate row {key}')
            n, s, l, q = (int(row[k]) for k in ('cases','SCA_hits','LCA_hits','wording_hits'))
            check(n == {'CF-RM':3000, 'T-RM':1864}[key[2]] and 0<=s<=l<=n and
                  2*s+l<=q<=s+2*l, f'Inconsistent counts for {key}')
            values = [100*s/n, 100*l/n, 100*q/(3*n)]
            check(all(abs(x-float(row[m+'_pct']))<0.000051 for x,m in zip(values,METRICS)),
                  f'Wrong percentage for {key}')
            grouped[key][seed] = values
    out = []
    for (reader, mode, split), runs in sorted(grouped.items()):
        expected = {'-'} if mode in {'eair','no_selector','no_both'} else {'17','42','123'}
        check(set(runs) == expected, 'Wrong seed set')
        item = dict(reader=reader,mode=mode,split=split,n_runs=len(runs))
        for m, vals in zip(METRICS,zip(*runs.values()),strict=True):
            item[m] = {'mean_pct':round(statistics.mean(vals),4),
                       'sd_pp':round(statistics.stdev(vals),4) if len(vals)>1 else None}
        out.append(item)
    return out
