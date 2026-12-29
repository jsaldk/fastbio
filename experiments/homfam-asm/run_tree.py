"""Time the dynamic tree from the same frozen distance matrix in every language."""
import hashlib
import pathlib
import sys
import subprocess
from statistics import median

from verify import measure


def main():
    raw = pathlib.Path(sys.argv[1])
    programs = sys.argv[2:]
    assert len(programs) >= 2
    with raw.open('rb', buffering=0) as f:
        n = int.from_bytes(f.read(8), 'little')
        if not (2 <= n <= 100000 and raw.stat().st_size == 8 + n*(n-1)*4):
            raise ValueError('bad triangle')
        print(f'{n} leaves, {n-1} merges')
        f.seek(0)
        ref = subprocess.check_output([programs[0]], stdin=f)
        if len(ref) != (n-1)*32:
            raise ValueError('bad reference length')
        digest = hashlib.sha256(ref).hexdigest()
        print('ordered merge and length SHA-256', digest)
        for program in programs[1:]:
            f.seek(0)
            got = subprocess.check_output([program], stdin=f)
            if got != ref:
                offset = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y),
                              min(len(ref), len(got)))
                raise ValueError(f'{program} differs at join {offset//32}, byte {offset%32}')
        results = {p: [] for p in programs}
        for r in range(8):
            for p in (programs if r % 2 else programs[::-1]):
                ms, rss, h = measure(p, f)
                if h != digest:
                    raise ValueError(f'{p} differs in round {r}')
                print(f'round={r} {p} ms={ms:.3f} peak_KiB={rss}')
                if r:
                    results[p].append((ms, rss))
        for p, rows in results.items():
            ms = median(row[0] for row in rows)
            rss = max(row[1] for row in rows)
            print(f'TREE {p} exact=7/7 median_ms={ms:.3f} maxrss_KiB={rss}')


if __name__ == '__main__':
    main()
