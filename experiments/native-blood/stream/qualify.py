"""Compare the bounded assembly command with #63. Real FASTA stays on-node."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil

from cache_state import condition
from stream_arms import ARMS
from statistics import median
import subprocess as sp
import tempfile
import time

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


def sample_rss(cmd, path, out, reference, cpu):
    """Separate Linux observations. Sampling can miss a short-lived peak."""
    peak = hwm = samples = 0
    with out.open('wb') as dest, tempfile.TemporaryFile(dir=out.parent) as err:
        with sp.Popen([*cmd, path], stdin=sp.DEVNULL, stdout=dest, stderr=err,
                      preexec_fn=lambda: os.sched_setaffinity(0, {cpu})) as proc:
            base = Path('/proc')/str(proc.pid)
            deadline = time.monotonic() + 3600
            try:
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('RSS observation timed out')
                    try:
                        status = (base/'status').read_bytes()
                        rollup = (base/'smaps_rollup').read_bytes()
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    m = re.search(rb'^VmHWM:\s+(\d+) kB', status, re.M)
                    if m:
                        hwm = max(hwm, int(m[1]))
                    m = re.search(rb'^Rss:\s+(\d+) kB', rollup, re.M)
                    if m:
                        samples += 1
                        peak = max(peak, int(m[1]))
                    time.sleep(.0001)
                if proc.wait(timeout=max(1, deadline-time.monotonic())) or err.tell():
                    raise RuntimeError('RSS observation failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
    verify(out, reference)
    return dict(smaps_peak_KiB=peak or None, VmHWM_KiB=hwm or None, samples=samples)


def parity(bins, root, candidates):
    path = root/'edge.fa'
    count = 0
    for header in (False, True):
        flags = ['-H', '-i'] if header else ['-i']
        for raw in itertools.chain(edge_cases(), edges(), boundaries()):
            path.write_bytes(raw)
            truth = oracle(raw, header)
            for key in (*candidates, 'split37'):
                invoke([bins/key, *flags], path, truth)
            count += 1
        for key in candidates:
            for source in (root/'absent', path):
                with open('/dev/full', 'wb') as sink:
                    code = sp.run([bins/key, *flags, source], stdout=sink,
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
                          speed_vs_63=median(r['asm'][0]/r[key][0] for r in rows),
                          speedup=median(ratios), candidate_wins=sum(x > 1 for x in ratios))
        if key in ARMS:
            baseline, defines = ARMS[key]
            pairs = [r[baseline][0]/r[key][0] for r in rows]
            stats[key].update(control=baseline, defines=defines,
                              speed_vs_control=median(pairs),
                              wins_vs_control=sum(x > 1 for x in pairs))
    return stats


def cell(args, path, tag, header, root):
    bins = args.bin
    cmds = commands(bins, header)
    flags = ['-H', '-i'] if header else ['-i']
    cmds[CANDIDATE] = [bins/CANDIDATE, *flags]
    if not args.all:
        cmds = {k: cmds[k] for k in ('asm', CANDIDATE)}
    if args.window:
        cmds['window'] = [bins/'window', *flags]
    if args.long128:
        cmds['long128'] = [bins/'long128', *flags]
        if args.all:
            cmds['stream73'] = [bins/'stream73', '-Hi' if header else '-i']
    if args.stream_sweep:
        for key in ARMS:
            cmds[key] = [bins/key, *flags]
    reference, out = root/'stock.out', root/'actual.out'
    run([bins/'stock', 'sizes', *flags], path, reference)
    if not args.file:
        if reference.read_bytes() != oracle(path.read_bytes(), header):
            raise ValueError('stock failed independent oracle')
    # Enforce the hard limit separately, outside the timed region.
    for key in args.candidates:
        run(cmds[key], path, out, capped=True)
        verify(out, reference)
    for cmd in cmds.values():
        run(cmd, path, out)
        verify(out, reference)
    rows = []
    checks = []

    def prepare(key):
        if args.cache:
            present, pages = condition(path, args.cache)
            checks.append([key, present, pages])

    for order in orders(cmds, args.cycles, tag+str(header)):
        row = {}
        for key in order:
            prepare(key)
            row[key] = run(cmds[key], path, out, bins/'measure')
            verify(out, reference)
        rows.append(row)
    size = path.stat().st_size
    stats = summary(rows, size)
    probes = {}
    if args.sample_rss:
        os.sched_setaffinity(0, {args.observer})
        try:
            for key, cmd in cmds.items():
                probes[key] = []
                for _ in range(3):
                    prepare(key)
                    probes[key].append(sample_rss(cmd, path, out, reference, args.cpu))
        finally:
            os.sched_setaffinity(0, {args.cpu})
    for key, metric in stats.items():
        seen = [metric['max_peak_KiB']]
        for sample in probes.get(key, []):
            seen.extend([sample['smaps_peak_KiB'] or 0, sample['VmHWM_KiB'] or 0])
        metric['observed_peak_KiB'] = max(seen) or None
        if args.window:
            metric['speed_vs_window'] = median(r['window'][0]/r[key][0] for r in rows)
        metric['wins_vs_63'] = sum(r[key][0] < r['asm'][0] for r in rows)
    for key in args.candidates:
        print(tag, '-Hi' if header else '-i', len(rows), 'rounds', key,
              round(stats[key]['speed_vs_63'], 3), 'x #63, max KiB',
              stats[key]['observed_peak_KiB'], flush=True)
    return dict(case=tag, header=header, cache=args.cache, cache_checks=checks,
                input_bytes=size, output_bytes=reference.stat().st_size,
                output_sha256=sha(reference), capped_parity=True, summary=stats,
                trials_ns_peak_KiB=rows, memory_probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--file', action='append', type=Path, help='stable, plain, regular FASTA')
    parser.add_argument('--cycles', type=int, default=3)
    parser.add_argument('--all', action='store_true', help='include Rust and native Blood in timings')
    parser.add_argument('--startup', action='store_true', help='only empty and single-record inputs')
    parser.add_argument('--stream-sweep', action='store_true',
                        help='compare read sizes, readahead, output, header carry and LF tally')
    parser.add_argument('--long128', action='store_true', help='add long-record window and retain #73')
    parser.add_argument('--cache', choices=['cold', 'warm'], help='verify private input residency')
    parser.add_argument('--window', action='store_true', help='also time the 512 KiB mapping')
    parser.add_argument('--sample-rss', action='store_true', help='three extra untimed /proc runs')
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    args.candidates = [CANDIDATE] + (['window'] if args.window else [])
    if args.long128:
        if not args.window:
            parser.error('--long128 requires --window')
        args.candidates.append('long128')
    if args.stream_sweep:
        if not args.long128:
            parser.error('--stream-sweep requires --window --long128')
        args.candidates.extend(ARMS)
    if args.cache and not args.file:
        parser.error('--cache requires --file')
    args.observer = min(os.sched_getaffinity(0)-{args.cpu}, default=args.cpu)
    if args.startup and args.file:
        parser.error('choose startup or real files')
    if args.cycles < 1:
        parser.error('positive cycles required')
    if 'puma' in (platform.node() + ' ' + os.getenv('SLURM_JOB_NODELIST', '')).lower():
        parser.error('use a non-Puma host')
    if args.output.exists():
        parser.error('choose a new report path')
    os.sched_setaffinity(0, {args.cpu})
    args.bin = args.bin.resolve()
    keys = ['stock', 'asm', *args.candidates, 'split37', 'measure']
    if args.all:
        keys.extend(['packed', 'stream', 'bounded', 'sizes'])
        if args.long128:
            keys.append('stream73')
    hashes = {k: sha(args.bin/k) for k in keys}
    if len(set(hashes.values())) != len(keys):
        raise ValueError('expected distinct binaries')
    report = dict(cpu=next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text()
                           .splitlines() if s.startswith('model name')),
                  affinity=args.cpu, observer_cpu=args.observer if args.sample_rss else None,
                  kernel=platform.release(), job=os.getenv('SLURM_JOB_ID'),
                  binaries=hashes, source=sha(HERE/'stream.S'), cap_bytes=CAP, results=[])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        report['edges_per_build'] = parity(args.bin, root, args.candidates)
        cases = args.file or ['empty', 'one', 'short', 'medium', 'wrapped', 'long', 'tiny',
                              'prot600x6', 'prot600x48', 'prot600x384', 'giant']
        if args.startup:
            cases = cases[:2]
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
            original = path
            before = sha(original)
            if args.cache:
                # Never evict a shared dataset. Write a new inode on local storage.
                path = root/'private.fa'
                with original.open('rb') as src, path.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 1048576)
                    dst.flush()
                    os.fsync(dst.fileno())
                if sha(path) != before:
                    raise RuntimeError('private copy mismatch')
            for header in (False, True):
                result = cell(args, path, tag, header, root)
                result['input_sha256'] = before
                report['results'].append(result)
            if sha(path) != before or (args.cache and sha(original) != before):
                raise RuntimeError('input changed')
    with args.output.open('x') as out:
        json.dump(report, out, indent=1, allow_nan=False)
        out.write('\n')
    if args.cache and any(not c['summary'][k]['observed_peak_KiB']
                          for c in report['results'] for k in args.candidates):
        raise SystemExit('peak RSS not observed')
    if any((c['summary'][k]['observed_peak_KiB'] or 0) * 1024 >= 1000000
           for c in report['results'] for k in args.candidates):
        raise SystemExit('peak RSS exceeded 1 MB')


if __name__ == '__main__':
    main()
