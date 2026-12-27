#!/usr/bin/env python3
"""Joint time and peak-memory qualification for the published FastBio catalog."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / 'experiments/native-blood/stream/measure.c'
SIDES = ('baseline', 'candidate')


def catalog():
    """Only entries in the two published tables. Never scan tools/."""
    readme = (ROOT / 'README.md').read_text()
    tools = {}
    counts = re.search(r'(\d+) native tools and (\d+) Python runners', readme)
    if not counts:
        raise ValueError('published catalog counts missing')
    for section, count in zip(('native-tools', 'python-runners'), counts.groups()):
        body = readme.split(f'<tbody id="{section}">', 1)[-1].split('</tbody>', 1)[0]
        names = re.findall(r'<b><a href="tools/([\w.-]+)/README\.md">', body)
        if len(names) != int(count) or len(set(names)) != len(names) or tools.keys() & set(names):
            raise ValueError(f'check published table {section}')
        tools.update(dict.fromkeys(names, section))
    return tools


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(work):
    results = {}
    for p in sorted(work.rglob('*')):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError('use regular files for outputs')
        if p.is_file():
            results[p.relative_to(work).as_posix()] = sha(p)
    return results


def validate_spec(spec):
    if spec['tool'] not in catalog():
        raise ValueError('tool outside the published tables')
    if spec['device'] not in ('cpu', 'gpu'):
        raise ValueError('device must be cpu or gpu')
    if not re.fullmatch('[a-f0-9]{64}', spec['workload_sha256']):
        raise ValueError('invalid workload fingerprint')


def score(report):
    """Classify a matched workload. Any missing measurement blocks a win."""
    validate_spec(report)
    pairs = report['pairs']
    if not isinstance(pairs, list) or not pairs or len(pairs) % 2:
        raise ValueError('balanced pairs required')
    fields = ['peak_rss_bytes']
    if report['device'] == 'gpu':
        fields.append('peak_vram_bytes')
    times = []
    observed = None
    for i, pair in enumerate(pairs):
        if pair['first'] != SIDES[i % 2]:
            raise ValueError('expected alternating AB/BA order')
        for side in SIDES:
            r = pair[side]
            if type(r['status']) is not int or r['status'] != 0:
                raise ValueError('nonzero or invalid exit')
            if r['workload_sha256'] != report['workload_sha256']:
                raise ValueError('workload changed')
            outputs = r['outputs']
            if not isinstance(outputs, dict) or not {'stdout', 'stderr'} <= outputs.keys():
                raise ValueError('incomplete output manifest')
            if not all(re.fullmatch('[a-f0-9]{64}', value) for value in outputs.values()):
                raise ValueError('invalid output digest')
            if observed is None:
                observed = outputs
            if outputs != observed:
                raise ValueError('output mismatch or nondeterministic baseline')
            for key in ['wall_ns', *fields]:
                if type(r.get(key)) is not int or r[key] <= 0:
                    raise ValueError(f'missing or invalid {key}')
        times.append(pair['baseline']['wall_ns'] / pair['candidate']['wall_ns'])
    peaks = {field: {s: max(p[s][field] for p in pairs) for s in SIDES} for field in fields}
    speed = median(times)
    # Strict Pareto dominance. A speed gain never cancels a memory regression.
    ratios = [speed, *(p['baseline'] / p['candidate'] for p in peaks.values())]
    if min(ratios) == max(ratios) == 1:
        verdict = 'tie'
    elif min(ratios) >= 1:
        verdict = 'improvement'
    elif max(ratios) <= 1:
        verdict = 'regression'
    else:
        verdict = 'tradeoff'
    return dict(tool=report['tool'], device=report['device'], exact=True, pairs=len(times),
                paired_speedup=speed, peaks=peaks, verdict=verdict)


def run_cpu(tool, input_path, baseline, candidate, cycles):
    """For trusted, single-process CPU commands writing only in their fresh cwd."""
    if tool not in catalog() or cycles < 1:
        raise ValueError('published tool and positive cycles required')
    if 'puma' in (platform.node() + ' ' + os.getenv('SLURM_JOB_NODELIST', '')).lower():
        raise ValueError('use a non-Puma host')
    path = input_path.resolve(strict=True)
    fingerprint = sha(path)
    commands = {}
    for side, argv in zip(SIDES, (baseline, candidate)):
        if (not isinstance(argv, list) or not all(isinstance(s, str) for s in argv)
                or '{input}' not in argv or not Path(argv[0]).is_absolute()):
            raise ValueError('provide absolute executable and {input} as a separate argument')
        commands[side] = [str(path) if s == '{input}' else s for s in argv]
    report = dict(tool=tool, device='cpu', workload_sha256=fingerprint, pairs=[],
                  executables={s: sha(Path(c[0])) for s, c in commands.items()})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe, reading = root/'measure', root/'reading'
        sp.run(['cc', '-O2', str(PROBE), '-o', str(probe)], check=True)

        def sample(side):
            reading.unlink(missing_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as work:
                cwd = Path(work)
                (cwd/'files').mkdir()
                with (cwd/'stdout').open('wb') as out, (cwd/'stderr').open('wb') as err:
                    sp.run([probe, reading, *commands[side]], cwd=cwd/'files',
                           stdin=sp.DEVNULL, stdout=out, stderr=err, check=True)
                ns, kib = map(int, reading.read_text().split())
                if sha(path) != fingerprint:
                    raise ValueError('input changed')
                return dict(wall_ns=ns, peak_rss_bytes=kib*1024, status=0,
                            workload_sha256=fingerprint, outputs=manifest(cwd))

        warm = [sample(s)['outputs'] for s in SIDES]
        if warm[0] != warm[1]:
            raise ValueError('warmup output mismatch')
        for _ in range(cycles):
            for order in (SIDES, SIDES[::-1]):
                pair = dict(first=order[0])
                for side in order:
                    pair[side] = sample(side)
                    if pair[side]['outputs'] != warm[0]:
                        raise ValueError('output changed after warmup')
                report['pairs'].append(pair)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('list')
    sub.add_parser('score').add_argument('report', type=Path)
    cpu = sub.add_parser('cpu')
    cpu.add_argument('tool')
    cpu.add_argument('input', type=Path)
    cpu.add_argument('report', type=Path)
    cpu.add_argument('--baseline', required=True, type=json.loads)
    cpu.add_argument('--candidate', required=True, type=json.loads)
    cpu.add_argument('--cycles', type=int, default=5)
    args = parser.parse_args()
    if args.mode == 'list':
        print(json.dumps(catalog(), indent=2))
        return
    if args.mode == 'cpu':
        report = run_cpu(args.tool, args.input, args.baseline, args.candidate, args.cycles)
        with args.report.open('x') as out:
            json.dump(report, out, indent=2)
    else:
        report = json.loads(args.report.read_text())
    result = score(report)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result['verdict'] != 'improvement':
        raise SystemExit(1)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, sp.CalledProcessError) as error:
        raise SystemExit(f'qualification blocked ({error})')
