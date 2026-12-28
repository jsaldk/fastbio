"""Fresh-process matched ufasta trials. Run in this checkout, on one Linux CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bounded.bench import edges, expected, write_data
from sizes import edge_cases
from fixtures import fixture

PROTEINS = HERE.parents[2] / 'tools/cdhit-fast/tests/data/prot600.fa'
BLOCK = 262144


def digest(data):
    return hashlib.sha256(data).hexdigest()


def oracle(raw, header):
    # Independent multiline regex, no block boundaries or per-byte Python loop.
    out = bytearray()
    last = None
    for hit in re.finditer(rb'(?m)^>|\Z', raw):
        end = hit.start()
        if last is not None:
            lf = raw.find(b'\n', last, end)
            start = end if lf < 0 else lf + 1
            if header:
                out.extend(re.match(rb'[^ \t\r\n]*', raw[last+1:start])[0] + b' ')
            length = end - start - raw.count(b'\n', start, end)
            out.extend(b'%d %d %d\n' % (length, start, end))
        last = end
    return bytes(out)


def boundaries():
    # Finish a partial, full or overflowing batch after crossing a read.
    row = b'>id\n' + b'A'*260 + b'\n'
    for n in (1023, 1024, 1025):
        yield row*(n-1) + b'>last'
    for k in (63, 64, 65, 127, 128, 129, 255, 256, 257):
        yield b'>a\n' + b'A'*(k-1) + b'\n>b\nX'
        yield b'>a\n' + b'A'*k + b'>inline\n\n>b\n'
        yield b'>a\n' + (b'B'*59 + b'\n')*k + b'>c'
    for delta in (-2, -1, 0, 1, 2):
        k = BLOCK + delta
        yield b'>a\n' + b'A'*(k-4) + b'\n>b\n>c\n'
        yield b'>x\n' + b'K'*(k-3) + b'>inline\r\n>next'
        yield b'X'*(k-1) + b'\n>x\nABC'
        yield b'>' + b'z'*(k-1) + b'\n>last\n'
        yield b'>x\n' + b'\n'*(k-3) + b'>id\tword\nB'
    yield b'>' + b'x'*(BLOCK*4)
    yield b'>a\n' + b'A'*(BLOCK*9) + b'\n>b'
    yield b'>a\n' + b'X\n'*(BLOCK*3) + b'>b\r\n\r\n'
    yield b'>id\nX\n'*1024 + b'>z\n>tail'
    yield b'>' + b'x'*(BLOCK*3) + b'\tignored\n>next\nX'


def commands(bins, header):
    flags = ['-H', '-i'] if header else ['-i']
    d = {k: [bins/k, 'sizes', *flags] for k in ('stock', 'packed')}
    if not header:
        d['sizes'] = [bins/'sizes']
    d['bounded'] = [bins/'bounded', '-Hi' if header else '-i']
    d['asm'] = [bins/'asm', *flags]
    d['stream'] = [bins/'stream', '-Hi' if header else '-i']
    return d


def invoke(cmd, path, truth, probe=None):
    out = path.with_suffix('.out')
    report = path.with_suffix('.report')
    prefix = []
    if probe:
        report.unlink(missing_ok=True)
        prefix = [probe, report]
    with out.open('wb') as dest:
        run = subprocess.run([*prefix, *cmd, path], stdin=subprocess.DEVNULL,
                             stdout=dest, stderr=subprocess.PIPE, timeout=120)
    if run.returncode or run.stderr or out.read_bytes() != truth:
        raise ValueError((cmd, run.returncode, run.stderr[:160], digest(path.read_bytes()),
                          len(truth), out.stat().st_size))
    if probe:
        ns, kib = map(int, report.read_text().split())
        if ns <= 0 or kib < 0:
            raise ValueError('invalid measurement')
        return [ns, kib]


def validate(bins, path):
    checked = {}
    for header in (False, True):
        cmds = commands(bins, header)
        for group in (edge_cases, edges, boundaries):
            count = 0
            for raw in group():
                truth = expected(raw, header)
                if oracle(raw, header) != truth:
                    raise ValueError('oracles disagree')
                path.write_bytes(raw)
                for cmd in cmds.values():
                    invoke(cmd, path, truth)
                count += 1
            checked[f'{header}/{group.__name__}'] = count
    for flag in ('-i', '-Hi'):
        for file in (path.parent/'missing', path):
            with open('/dev/full', 'wb') as full:
                rc = subprocess.run([bins/'stream', flag, file], stdout=full,
                                    stderr=subprocess.PIPE, timeout=10).returncode
                if rc <= 0:
                    raise ValueError('expected nonzero error exit')
    return checked


def orders(cmds, cycles, seed):
    rng = random.Random(seed)
    names = list(cmds)
    for _ in range(cycles):
        rng.shuffle(names)
        for i in range(len(names)):
            row = names[i:] + names[:i]
            yield row
            yield row[::-1]


def workload(path, name):
    if name == 'empty':
        path.write_bytes(b'')
    elif name == 'one':
        path.write_bytes(b'>id\nACGT\n')
    elif name == 'short':
        fixture('ufasta', path.parent, 17)
    elif name in ('medium', 'wrapped', 'long'):
        width, lines, count = {'medium': (250, 1, 80000), 'wrapped': (60, 4, 80000),
                               'long': (2000, 1, 12000)}[name]
        with path.open('wb') as f:
            for i in range(count):
                f.write(b'>id%d\n' % i + (b'X'*(width+i%23)+b'\n')*lines)
    elif name == 'tiny':
        write_data(path, name)
    elif name == 'giant':
        with path.open('wb') as f:
            f.write(b'>one\n')
            for _ in range(128):
                f.write(b'A'*BLOCK)
    else:
        raw = PROTEINS.read_bytes()
        if not raw.endswith(b'\n'):
            raise ValueError('unexpected fixture')
        with path.open('wb') as f:
            for _ in range(int(name.removeprefix('prot600x'))):
                f.write(raw)


def summarize(rows, size):
    stats = {}
    for name in rows[0]:
        ns = [r[name][0] for r in rows]
        ratios = [r[name][0]/r['stream'][0] for r in rows]
        stats[name] = dict(median_ms=median(ns)/1e6,
                           MiB_s=size*1e9/median(ns)/2**20 if size else None,
                           median_peak_KiB=median(r[name][1] for r in rows),
                           max_peak_KiB=max(r[name][1] for r in rows),
                           paired_stream_speedup=median(ratios),
                           stream_wins=sum(x > 1 for x in ratios))
    return stats


def benchmark(bins, path, cycles):
    for name in ('empty', 'one', 'short', 'medium', 'wrapped', 'long', 'tiny',
                 'prot600x6', 'prot600x48', 'prot600x384', 'giant'):
        workload(path, name)
        raw = path.read_bytes()
        for header in (False, True):
            truth = oracle(raw, header)
            cmds = commands(bins, header)
            for cmd in cmds.values():
                invoke(cmd, path, truth)
            rows = []
            repeats = cycles * (3 if name in ('empty', 'one') else 1)
            for order in orders(cmds, repeats, name+str(header)):
                rows.append({k: invoke(cmds[k], path, truth, bins/'measure') for k in order})
            stats = summarize(rows, len(raw))
            print(name, header, len(rows), 'ms, KiB, paired speedup vs control',
                  {k: (round(s['median_ms'], 3), s['median_peak_KiB'],
                       round(s['paired_stream_speedup'], 3)) for k, s in stats.items()}, flush=True)
            yield dict(case=name, header=header, input_bytes=len(raw), output_bytes=len(truth),
                       input_sha256=digest(raw), output_sha256=digest(truth), summary=stats,
                       trials_ns_peak_KiB=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cycles', type=int, default=1)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error('positive cycles required')
    if 'puma' in (platform.node() + ' ' + os.getenv('SLURM_JOB_NODELIST', '')).lower():
        parser.error('use a non-Puma host')
    os.sched_setaffinity(0, {args.cpu})
    bins = args.bin.resolve()
    keys = [*commands(bins, False), 'measure']
    hashes = {k: digest((bins/k).read_bytes()) for k in keys}
    if len(set(hashes.values())) != len(keys):
        raise ValueError('distinct executables required')
    cpu = next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
               if s.startswith('model name'))
    report = dict(cpu=cpu, affinity=args.cpu, kernel=platform.release(), python=platform.python_version(),
                  binaries=hashes, source=digest((HERE/'main.blood').read_bytes()), results=[])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'sizes.fa'
        report['checked'] = validate(bins, path)
        print(report['checked'], flush=True)
        if not args.check_only:
            report['results'].extend(benchmark(bins, path, args.cycles))
    args.output.write_text(json.dumps(report, allow_nan=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
