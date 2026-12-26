#!/usr/bin/env python3
"""Measure complete CLI processes on a fixed local workload with independent output checks."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

MIB = 1 << 20


def digest(path, compressed=False):
    with (gzip.open if compressed else open)(path, 'rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def emit(kind, **fields):
    print(kind, json.dumps(fields, sort_keys=True), flush=True)


def check_size_change(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def run_matrix(name, arms, expected, raw_bytes, root, repeats, *, compressed=False, keep=()):
    """Shuffle each pair of rounds, then reverse the order. Charge startup and all output writes."""
    rng = random.Random(2317)
    samples = {key: [] for key in arms}
    sizes = {key: [] for key in arms}
    target = root / 'candidate'
    order = list(arms)
    for trial in range(-1, repeats):
        if trial % 2 == 0:
            rng.shuffle(order)
        elif trial > 0:
            order.reverse()
        for key in order:
            with open(target, 'wb') as out:
                start = time.perf_counter_ns()
                proc = subprocess.run(arms[key], stdin=subprocess.DEVNULL, stdout=out,
                                      stderr=subprocess.PIPE, timeout=300)
            elapsed_ns = time.perf_counter_ns() - start
            if proc.returncode:
                raise RuntimeError(f'{key} exited {proc.returncode}: {proc.stderr[:200]!r}')
            if digest(target, compressed) != expected:
                raise ValueError(f'{name} {key} round {trial} failed output parity')
            n = target.stat().st_size
            if trial == -1:
                if key in keep:
                    target.replace(root / (key + '.gz'))
                continue
            sizes[key].append(n)
            samples[key].append(elapsed_ns)
            emit('SAMPLE', group=name, trial=trial, arm=key, ns=elapsed_ns, bytes=n)
    for key, times in samples.items():
        median = statistics.median(times)
        if len(set(sizes[key])) != 1:
            raise ValueError(f'{key} output size changed across runs')
        emit('RESULT', group=name, arm=key, raw=raw_bytes, size=sizes[key][0],
             median_ms=round(median/1e6, 3), min_ms=round(min(times)/1e6, 3),
             max_ms=round(max(times)/1e6, 3), mb_s=round(raw_bytes*1000/median, 3),
             argv=list(map(str, arms[key][:-1])))
    return {key: (statistics.median(samples[key]), sizes[key][0]) for key in arms}


def within_budget(results, percent):
    # Integer arithmetic avoids rounding a one-byte violation into the limit.
    reference = results['p6'][1]
    eligible = (key for key, (_, size) in results.items()
                if key.startswith('f') and 100*size <= (100+percent)*reference)
    return min(eligible, key=lambda key: (results[key], key), default=None)


def codec(args, root):
    source = args.input.resolve(strict=True)
    identity = check_size_change(source)
    raw_bytes = source.stat().st_size
    truth = digest(source)
    emit('FIXTURE', sha256=truth, bytes=raw_bytes)
    fast = args.bin / 'fastgz'
    p = str(args.threads)
    variants = {'auto': [], 'single-6': ['-6', '-p', '1']}
    for level, block in ((1, '256K'), (1, '1M'), (1, '4M'), (3, '1M'), (4, '1M'),
                         (6, '256K'), (6, '1M'), (6, '4M')):
        variants[f'f{level}-{block}'] = [f'-{level}', '-p', p, '-b', block]
    if args.balanced:
        variants = {'auto': [], 'f1-1M': ['-1', '-p', p, '-b', '1M']}
        for level in (2, 3, 4, 5, 6):
            for block in ('256K', '512K', '1M'):
                variants[f'f{level}-{block}'] = [f'-{level}', '-p', p, '-b', block]
    encoders = {key: [fast, '-c', *flags, source] for key, flags in variants.items()}
    for level in (1, 6):
        encoders[f'p{level}'] = [args.pigz, '-n', '-c', '-p', p, f'-{level}', source]
    files = ['p6', 'f1-1M', 'f6-1M']
    measured = run_matrix('encode', encoders, truth, raw_bytes, root, args.repeats,
                          compressed=True, keep=files)
    selected = within_budget(measured, args.size_budget)
    if selected and selected not in files:
        # Keep only three wire formats in the general sweep. Recreate the winner
        # outside timing and independently verify it before any reader uses it.
        archive = root / (selected+'.gz')
        with archive.open('wb') as out:
            subprocess.run(encoders[selected], check=True, stdout=out, stdin=subprocess.DEVNULL,
                           timeout=300)
        if archive.stat().st_size != measured[selected][1] or digest(archive, True) != truth:
            raise ValueError('recreated archive changed')
        files.append(selected)
    for key in files:
        archive = root / (key+'.gz')
        decoders = {'fast-auto': [fast, '-d', '-c', archive],
                    'fast-one': [fast, '-d', '-c', '-p', '1', archive],
                    'fast': [fast, '-d', '-c', '-p', p, archive],
                    'pigz': [args.pigz, '-d', '-c', '-p', p, archive]}
        if args.rapidgzip:
            decoders['rapid'] = [args.rapidgzip, '-d', '-c', '--verify', '-P', p, archive]
        emit('WIRE', source=key, sha256=digest(archive), size=archive.stat().st_size)
        run_matrix('decode-'+key, decoders, truth, raw_bytes, root, args.repeats)
    if check_size_change(source) != identity or digest(source) != truth:
        raise ValueError('input changed during measurement')
    if selected:
        ns, size = measured[selected]
        base_ns, base_size = measured['p6']
        emit('CHOICE', arm=selected, flags=encoders[selected][1:-1],
             budget_pct=args.size_budget, vs_pigz6=round(base_ns/ns, 4),
             size_delta_pct=round(100*(size/base_size-1), 3))
    else:
        emit('CHOICE', arm=None, budget_pct=args.size_budget)


def io_cases(args, root):
    seqtk = args.bin / 'seqtk-fast'
    ufasta = args.bin / 'ufasta-fast'
    counts = sorted({1, min(args.threads, 2), args.threads})
    for label, rows, width in [('tiny', 256, 63), ('short', 262144, 127),
                               ('long', 13, 2*MIB+1)]:
        path = root / (label+' records.fa')
        oracle = hashlib.sha256()
        with path.open('wb') as out:
            for i in range(rows):
                header = f'>id{i%1009}\n'.encode()
                body = (bytes([65+i%20]) * (width + (i % 3) - 1))
                oracle.update(header + body + b'\n')
                out.write(header)
                for offset in range(0, len(body), 79):
                    out.write(body[offset:offset+79] + b'\n')
        arms = {'seq-auto': [seqtk, 'seq', '-A', path],
                'ufa-auto': [ufasta, '--threads', 'auto', 'one', path],
                'ufa-scalar': [ufasta, '--simd', 'scalar', '--threads', '1', 'one', path]}
        for n in counts:
            arms[f'seq-{n}'] = [seqtk, '-@', str(n), 'seq', '-A', path]
            arms[f'ufa-{n}'] = [ufasta, '--threads', str(n), 'one', path]
        run_matrix(label, arms, oracle.hexdigest(), path.stat().st_size, root, args.repeats)
    # SHA-256, UTF-8 paths, sizes, nanosecond timestamps and order all checked independently.
    tree = root / 'files'
    tree.mkdir()
    for label, count, size in [('small-tree', 32, 127), ('large-tree', 8192, 4097)]:
        expected = hashlib.sha256(b'size\tmtime_ns\tsha256\trelpath\n')
        for i in range(count):
            name = f'file {i:06}.txt'
            content = (f'{i:08}'.encode() * (size//8+1))[:size]
            path = tree / name
            path.write_bytes(content)
            line = f'{size}\t{path.stat().st_mtime_ns}\t{hashlib.sha256(content).hexdigest()}\t{name}\n'
            expected.update(line.encode())
        arms = {str(n): [args.bin/'fastmanifest', 'hash', '--threads', str(n), tree]
                for n in counts}
        run_matrix(label, arms, expected.hexdigest(), count*size, root, args.repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['gzip', 'io'])
    parser.add_argument('--bin', type=Path, required=True, help='directory containing release tools')
    parser.add_argument('--input', type=Path, help='immutable regular file for gzip mode')
    parser.add_argument('--pigz', default='pigz')
    parser.add_argument('--rapidgzip', help='optional decoder executable with --verify support')
    parser.add_argument('--balanced', action='store_true', help='denser gzip level and block sweep')
    parser.add_argument('--size-budget', type=int, default=15, help='max percent over pigz -6 size')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--scratch', type=Path)
    args = parser.parse_args()
    args.bin = args.bin.resolve(strict=True)
    if args.size_budget < 0:
        parser.error('size budget must be nonnegative')
    if args.repeats < 2 or args.repeats % 2:
        parser.error('use an even number of measured rounds, minimum 2')
    if args.mode == 'gzip' and (not args.input or not args.input.is_file() or not args.input.stat().st_size):
        parser.error('gzip requires a nonempty regular file')
    available = sorted(os.sched_getaffinity(0))
    budget = min(24, len(available), int(os.getenv('SLURM_CPUS_PER_TASK') or 24))
    if not 1 <= args.threads <= budget:
        parser.error(f'threads must be between 1 and {budget}')
    os.sched_setaffinity(0, available[:args.threads])
    emit('RUN', cpus=sorted(os.sched_getaffinity(0)), rounds=args.repeats, mode=args.mode)
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        (codec if args.mode == 'gzip' else io_cases)(args, Path(tmp))
    emit('COMPLETE', mode=args.mode, parity=True)


if __name__ == '__main__':
    main()
