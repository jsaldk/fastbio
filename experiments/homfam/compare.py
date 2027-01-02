"""Linux CPU head-to-head. One fixed file, one tool, one core budget per invocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import threading


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def first_diff(left, right):
    with left.open('rb') as a, right.open('rb') as b:
        offset = 0
        while True:
            x, y = a.read(1048576), b.read(1048576)
            if x != y:
                return offset + next((i for i, (p, q) in enumerate(zip(x, y)) if p != q),
                                     min(len(x), len(y)))
            if not x:
                return None
            offset += len(x)


def emit(**data):
    print(json.dumps(data, sort_keys=True), flush=True)


def run(opt, name, exe, directory):
    dst, rss = directory / 'out', directory / 'rss'
    n = str(opt.threads)
    if opt.tool == 'mafft':
        flags = ['--thread', n, '--retree', '2', '--maxiterate', '0', str(opt.input)]
    elif opt.tool == 'famsa':
        flags = ['-t', n, '-keep_duplicates', str(opt.input), str(dst)]
    else:
        # The reference here is serial FastTree built with USE_DOUBLE.
        flags = ([] if name == 'stock' else ['-threads', n]) + [str(opt.input)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=n,
               RAYON_NUM_THREADS=n, LC_ALL='C')
    cmd = [str(exe), *flags]
    info = dict(name=name, cmd=cmd)
    with (directory / 'stderr').open('wb') as err, (dst if opt.tool != 'famsa' else directory / 'stdout').open('wb') as out:
        start = time.perf_counter()
        proc = subprocess.Popen(['/usr/bin/time', '-q', '-f', '%M', '-o', str(rss), *cmd],
                                cwd=directory, env=env, stdout=out, stderr=err, start_new_session=True)
        def expire():
            info['timeout'] = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timer = threading.Timer(opt.timeout, expire)
        timer.start()
        try:
            proc.wait()
            info.update(seconds=time.perf_counter() - start, status=proc.returncode)
        finally:
            timer.cancel()
    mem = rss.read_text().strip() if rss.exists() else ''
    info['peak_kib'] = int(mem) if mem.isdigit() else None
    if info.get('timeout') or proc.returncode or not dst.exists() or not dst.stat().st_size or info['peak_kib'] is None:
        with (directory / 'stderr').open('rb') as err:
            err.seek(max(0, os.fstat(err.fileno()).st_size - 400))
            info['error'] = err.read().decode(errors='replace') or 'invalid output or RSS'
    else:
        info.update(sha256=digest(dst), size=dst.stat().st_size)
    return info, dst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool', choices=['mafft', 'famsa', 'fasttree'])
    parser.add_argument('input', type=Path)
    parser.add_argument('program', nargs='+', help='stock=PATH current=PATH candidate=PATH ...')
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=7200)
    opt = parser.parse_args()
    programs = {}
    for pair in opt.program:
        name, _, raw = pair.partition('=')
        path = Path(raw).absolute()
        if not (name.isidentifier() and name not in programs and path.is_file() and os.access(path, os.X_OK)):
            parser.error(f'invalid program {pair}')
        programs[name] = path
    if 'stock' not in programs or len(programs) < 2:
        parser.error('specify stock and at least one other implementation')
    cpus = sorted(os.sched_getaffinity(0))
    if not (1 <= opt.threads <= len(cpus) and opt.reps >= 1 and opt.timeout > 0):
        parser.error('check CPU allocation, repetitions and timeout')
    cpus = cpus[:opt.threads]
    os.sched_setaffinity(0, cpus)
    opt.input = opt.input.resolve(strict=True)
    original = digest(opt.input)
    emit(input_sha256=original, input_name=opt.input.name, tool=opt.tool, cpus=cpus,
         binaries={k: digest(v) for k, v in programs.items()}, host=platform.node(),
         threads=opt.threads, job=os.getenv('SLURM_JOB_ID') or os.getenv('GITHUB_RUN_ID'))
    rounds, initial, failed = [], {}, False
    for r in range(opt.reps + 1):
        order = list(programs)
        if r % 2 == 0:
            order.reverse()
        with tempfile.TemporaryDirectory() as root:
            results, outputs = {}, {}
            for name in order:
                directory = Path(root) / name
                directory.mkdir()
                row, outputs[name] = run(opt, name, programs[name], directory)
                results[name] = row
                if digest(opt.input) != original:
                    raise RuntimeError(f'{name} changed the input')
            for name, row in results.items():
                valid = 'error' not in row and 'error' not in results['stock']
                if valid:
                    row['first_diff'] = first_diff(outputs['stock'], outputs[name])
                row['stock_exact'] = valid and row['first_diff'] is None
                row['repeat_exact'] = valid and initial.setdefault(name, row['sha256']) == row['sha256']
                failed |= not (row['stock_exact'] and row['repeat_exact'])
                emit(round=r, warmup=r == 0, **row)
            rounds.append(results)
    for name in programs:
        rows = [r[name] for r in rounds]
        exact = all(x['stock_exact'] and x['repeat_exact'] for x in rows)
        measured = [x for x in rows[1:] if 'error' not in x]
        stats = dict(summary=name, exact=exact, completed=len(measured), planned=opt.reps)
        if len(measured) == opt.reps:
            stats['median_s'] = statistics.median(x['seconds'] for x in measured)
            stats['max_peak_kib'] = max(x['peak_kib'] for x in measured)
        if exact:
            stats['paired_speedup'] = {
                ref: statistics.median(r[ref]['seconds'] / r[name]['seconds'] for r in rounds[1:])
                for ref in programs if ref != name and
                all(r[ref]['stock_exact'] and r[ref]['repeat_exact'] for r in rounds)
            }
        emit(**stats)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
