"""Summarize two text screens, refusing incomplete or mismatched comparisons."""
import csv
import json
from pathlib import Path
import statistics
import sys


def load(file):
    doc = json.loads(Path(file).read_text())
    rows = {}
    for row in doc['rows']:
        name = row['tool']
        if name in rows:
            raise ValueError(f'duplicate tool {name}')
        trial = row['trial']
        if trial['parity'] is not True:
            raise ValueError(f'{name} failed parity')
        times = trial['samples_ns']
        for values in times.values():
            if len(values) != doc['rounds'] or min(values) <= 0:
                raise ValueError(f'{name} missing or invalid samples')
        for metric, a, b in [('backport','original','backport'),
                              ('direct','original','direct'),
                              ('backport_vs_direct','direct','backport')]:
            ratios = [x/y for x, y in zip(times[a], times[b])]
            if trial[metric] != round(statistics.median(ratios), 4):
                raise ValueError(f'{name} inconsistent {metric}')
        rows[name] = row
    if not rows:
        raise ValueError('empty inventory')
    return rows


def compare(first, second, output):
    a, b = load(first), load(second)
    if a.keys() != b.keys():
        raise ValueError('different tool inventories')
    cols = ('tool','operation','site','line')
    metrics = ('direct','backport','backport_vs_direct')
    writer = csv.writer(output, delimiter='\t', lineterminator='\n')
    writer.writerow([*cols, *(m + run for run in ('_1','_2') for m in metrics), 'inspect'])
    for name in sorted(a):
        if any(a[name][k] != b[name][k] for k in cols):
            raise ValueError(f'{name} changed site')
        pair = [r[name]['trial'] for r in (a,b)]
        inspect = all(min(t['backport'], t['backport_vs_direct']) > 1.05 for t in pair)
        writer.writerow([*(a[name][k] for k in cols), *(t[m] for t in pair for m in metrics), int(inspect)])


if __name__ == '__main__':
    compare(sys.argv[1], sys.argv[2], sys.stdout)
