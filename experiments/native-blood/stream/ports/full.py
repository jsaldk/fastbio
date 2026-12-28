"""Extract only the original full-file pairs from the two archived #79 runs."""
import json
from pathlib import Path
from statistics import median
import sys


def extract(path, mode, job):
    report = json.loads(Path(path).read_bytes())
    if (str(report['job']) != job or report['cap_bytes'] != 999424
            or not report['source'].startswith('02de07d14e06')):
        raise ValueError('wrong job, cap or source')
    cells = [c for c in report['results'] if c['case'] == 'file-1']
    if len(cells) != 2 or {c['header'] for c in cells} != {False, True}:
        raise ValueError('missing or duplicate original file cells')
    for cell in cells:
        rows = cell['trials_ns_peak_KiB']
        count = 32 if cell['header'] else 34
        pages = (cell['input_bytes'] + 4095)//4096
        expected = pages if mode == 'warm' else 0
        if (not cell['capped_parity'] or cell['cache'] != mode or len(rows) != count
                or not cell['input_sha256'].startswith('82174a8b5a8d')
                or any(len(row) != count//2 for row in rows)):
            raise ValueError('unexpected workload or incomplete trials')
        checks = cell['cache_checks']
        if (len(checks) < sum(map(len, rows))
                or any((n, total) != (expected, pages) for _, n, total in checks)
                or [x[0] for x in checks[:sum(map(len, rows))]] != [k for r in rows for k in r]):
            raise ValueError('unverified cache state')
        peak = cell['summary']['window-seq']['observed_peak_KiB']
        stock = [r['stock'][0] for r in rows]
        window = [r['window-seq'][0] for r in rows]
        if min(stock+window) <= 0:
            raise ValueError('invalid timing')
        ratios = [a/b for a, b in zip(stock, window)]
        yield dict(job=job, mode=mode, header=cell['header'], bytes=cell['input_bytes'],
                   input_sha256=cell['input_sha256'], output_sha256=cell['output_sha256'],
                   stock_ms=median(stock)/1e6, window_seq_ms=median(window)/1e6,
                   paired_vs_stock=median(ratios), wins=sum(x > 1 for x in ratios),
                   rounds=count, observed_peak_KiB=peak, below_MB=bool(peak and 0 < peak*1024 < 1000000),
                   capped_parity=True)


def main(warm, cold):
    rows = [*extract(warm, 'warm', '1547186'), *extract(cold, 'cold', '1547187')]
    if len({r['input_sha256'] for r in rows}) != 1 or any(
            len({r['output_sha256'] for r in rows if r['header'] == h}) != 1 for h in (True, False)):
        raise ValueError('mismatched input or output hashes')
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
