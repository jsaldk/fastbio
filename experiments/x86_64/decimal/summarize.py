"""Verify retained records and summarize paired speedups. No dependencies."""
import hashlib
import json
import statistics
import sys
from pathlib import Path


def summarize(path):
    data = json.loads(path.read_text())
    for name in ('decimal.S', 'batch.S', 'check.c'):
        if hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() != data['files'][name]:
            raise ValueError(f'changed source: {name}')
    trials = data['trials']
    if len(trials) != 2 or any(len(trial) != 14 for trial in trials):
        raise ValueError('incomplete trials')
    print(path.name, 'vs original and vs packed, in that order')
    for mode in ['single', 'short', 'long', 'edge', 'mixed']:
        ratios = []
        for a, b in zip(*trials):
            if a['path'] != b['path']:
                raise ValueError('mismatched paths')
            samples = []
            for trial in (a, b):
                rows = trial['samples'][mode]
                if len(rows) != data['rounds'] or any(sorted(r[0]) != list('012') or
                        len(r) != 4 or min(r[1:]) <= 0 for r in rows):
                    raise ValueError('invalid rows')
                samples.extend(rows)
            pair = tuple(statistics.median(r[i] / r[2] for r in samples) for i in [1, 3])
            if mode == 'mixed':
                print(f"{a['path']} {pair[0]:.4f} {pair[1]:.4f}")
            ratios.append(pair)
        for ref, col in zip(('original', 'packed'), zip(*ratios)):
            wins = sum(r > 1 for r in col)
            print(f'{mode:6} vs {ref:8} {statistics.median(col):.4f} '
                  f'[{min(col):.4f}, {max(col):.4f}], {wins}/{len(col)} faster')


if __name__ == '__main__':
    for name in sys.argv[1:] or ['batch.json', 'scalar.json']:
        summarize(Path(name))
