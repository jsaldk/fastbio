"""Compare the bounded assembly command with #63. Real FASTA stays on-node."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess as sp
import tempfile

from compare import (HERE, boundaries, commands, edge_cases, edges, invoke,
                     oracle, orders, workload)

CANDIDATE = 'stream-asm'
CAP = 999424  # 976 KiB, below both 1 MB and 1 MiB


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def cap_address_space():
    resource.setrlimit(resource.RLIMIT_AS, (CAP, CAP))


def run(cmd, path, dest, probe=None, capped=False):
    prefix = []
    if probe:
        report = dest.parent/'reading'
        report.unlink(missing_ok=True)
        prefix = [probe, report]
    with dest.open('wb') as output:
        p = sp.run([*prefix, *cmd, path], stdin=sp.DEVNULL, stdout=output,
                   stderr=sp.PIPE, timeout=3600, check=False,
                   preexec_fn=cap_address_space if capped else None)
    if p.returncode or p.stderr:
        raise RuntimeError((cmd[0].name, p.returncode, len(p.stderr)))
    if probe:
        ns, rss = map(int, report.read_text().split())
        if ns <= 0 or rss < 0:
            raise ValueError('bad measurement')
        return [ns, rss]


def verify(actual, reference):
    # cmp checks bytes through EOF without materializing either file in Python.
    sp.run(['cmp', '-s', actual, reference], check=True)


def parity(bins, root):
    path = root/'edge.fa'
    count = 0
    for header in (False, True):
        flags = ['-H', '-i'] if header else ['-i']
        for raw in itertools.chain(edge_cases(), edges(), boundaries()):
            path.write_bytes(raw)
            truth = oracle(raw, header)
            for key in (CANDIDATE, 'split37'):
                invoke([bins/key, *flags], path, truth)
            count += 1
        for source in (root/'absent', path):
            with open('/dev/full', 'wb') as sink:
                code = sp.run([bins/CANDIDATE, *flags, source], stdout=sink,
                              stderr=sp.PIPE, timeout=10).returncode
                if code != 74:
                    raise RuntimeError('I/O error was not propagated')
    return count


def summary(rows, size):
    stats = {}
    for key in rows[0]:
        ns = median(r[key][0] for r in rows)
        peak = [r[key][1] for r in rows]
        ratios = [r[key][0]/r[CANDIDATE][0] for r in rows]
        stats[key] = dict(median_ms=ns/1e6, input_MiB_s=size/2**20*1e9/ns if size else None,
                          median_peak_KiB=median(peak), max_peak_KiB=max(peak),
                          speedup=median(ratios), candidate_wins=sum(x > 1 for x in ratios))
    return stats


def cell(args, path, tag, header, root):
    bins = args.bin
    cmds = commands(bins, header)
    flags = ['-H', '-i'] if header else ['-i']
    cmds[CANDIDATE] = [bins/CANDIDATE, *flags]
    if not args.all:
        cmds = {k: cmds[k] for k in ('asm', CANDIDATE)}
    reference, out = root/'stock.out', root/'actual.out'
    run([bins/'stock', 'sizes', *flags], path, reference)
    if not args.file:
        if reference.read_bytes() != oracle(path.read_bytes(), header):
            raise ValueError('stock failed independent oracle')
    # Enforce the hard limit separately, outside the timed region.
    run(cmds[CANDIDATE], path, out, capped=True)
    verify(out, reference)
    for cmd in cmds.values():
        run(cmd, path, out)
        verify(out, reference)
    rows = []
    for order in orders(cmds, args.cycles, tag+str(header)):
        row = {}
        for key in order:
            row[key] = run(cmds[key], path, out, bins/'measure')
            verify(out, reference)
        rows.append(row)
    size = path.stat().st_size
    stats = summary(rows, size)
    peak = stats[CANDIDATE]['max_peak_KiB']
    print(tag, '-Hi' if header else '-i', len(rows), 'rounds',
          round(stats['asm']['speedup'], 3), 'x #63, max KiB', peak, flush=True)
    return dict(case=tag, header=header, input_bytes=size, output_bytes=reference.stat().st_size,
                output_sha256=sha(reference), capped_parity=True, summary=stats,
                trials_ns_peak_KiB=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--file', action='append', type=Path, help='stable, plain, regular FASTA')
    parser.add_argument('--cycles', type=int, default=3)
    parser.add_argument('--all', action='store_true', help='include Rust and native Blood in timings')
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error('positive cycles required')
    if 'puma' in (platform.node() + ' ' + os.getenv('SLURM_JOB_NODELIST', '')).lower():
        parser.error('use a non-Puma host')
    if args.output.exists():
        parser.error('choose a new report path')
    os.sched_setaffinity(0, {args.cpu})
    args.bin = args.bin.resolve()
    keys = ['stock', 'asm', CANDIDATE, 'split37', 'measure']
    if args.all:
        keys.extend(['packed', 'stream', 'bounded', 'sizes'])
    hashes = {k: sha(args.bin/k) for k in keys}
    if len(set(hashes.values())) != len(keys):
        raise ValueError('expected distinct binaries')
    report = dict(cpu=next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text()
                           .splitlines() if s.startswith('model name')),
                  affinity=args.cpu, kernel=platform.release(), job=os.getenv('SLURM_JOB_ID'),
                  binaries=hashes, source=sha(HERE/'stream.S'), cap_bytes=CAP, results=[])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        report['edges_per_build'] = parity(args.bin, root)
        cases = args.file or ['empty', 'one', 'short', 'medium', 'wrapped', 'long', 'tiny',
                              'prot600x6', 'prot600x48', 'prot600x384', 'giant']
        for i, item in enumerate(cases):
            if args.file:
                tag, path = f'file-{i+1}', item.resolve(strict=True)
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError('expected nonempty real regular file')
                with path.open('rb') as f:
                    if f.read(1) != b'>':
                        raise ValueError('expected uncompressed FASTA starting with >')
            else:
                tag, path = item, root/'sizes.fa'
                workload(path, tag)
            before = sha(path)
            for header in (False, True):
                result = cell(args, path, tag, header, root)
                result['input_sha256'] = before
                report['results'].append(result)
            if sha(path) != before:
                raise RuntimeError('input changed')
    with args.output.open('x') as out:
        json.dump(report, out, indent=1, allow_nan=False)
        out.write('\n')
    if any(c['summary'][CANDIDATE]['max_peak_KiB'] * 1024 > 1000000 for c in report['results']):
        raise SystemExit('peak RSS exceeded 1 MB')


if __name__ == '__main__':
    main()
