"""Offline screen of unsigned decimal append helpers. Never writes to the checkout."""
import argparse
import difflib
import hashlib
import json
import re
import statistics
import subprocess as sp
import tempfile
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / 'helpers.json').read_text())
MODES = ('single', 'short', 'long', 'edge', 'mixed')
FLAGS = ['--edition=2021', '-O', '-C', 'overflow-checks=yes', '-C', 'target-cpu=x86-64-v3']


def checked_source(repo, case):
    path = repo / case['path']
    text = path.read_bytes().decode('utf-8')
    fn = re.escape(case['name'])
    pattern = rf'^#\[inline(?:\(always\))?\]\n(?:pub )?fn {fn}\([^\n]*\) \{{\n.*?^\}}'
    matches = re.findall(pattern, text, re.M | re.S)
    if len(matches) != 1 or hashlib.sha256(matches[0].encode()).hexdigest() != case['sha256']:
        raise ValueError(f"{path}: expected exactly one matching, unmodified {case['name']}")
    if re.search(r'\bmod\s+packed_decimal\b', text):
        raise ValueError(f'{path}: duplicate module name')
    return text, matches[0]


def generate(repo, refs):
    packed = (refs / 'backport.rs').read_text().split('#[test]')[0].rstrip()
    control = (refs / 'control.rs').read_text()
    modules = ['mod control {\n' + control + '}\n', (HERE / 'bench.rs').read_text()]
    entries, changes = [], []
    for i, case in enumerate(CASES):
        text, original = checked_source(repo, case)
        name = case['name']
        head = original.split('{', 1)[0].replace('mut v:', 'v:').replace('mut val:', 'val:')
        buf = re.search(r'(\w+): &mut Vec<u8>', head)[1]
        var, kind = re.search(r'(\w+): (u64|u32|usize)', head).groups()
        wide = var if kind == 'u64' else f'{var} as u64'
        new = (head + '{\n    packed_decimal::push_u64(' + buf + ', ' + wide + ');\n}\n\n'
               + 'mod packed_decimal {\n' + textwrap.indent(packed, '    ') + '\n}')
        changes.append((case['path'], text, text.replace(original, new, 1)))
        args = f'out, x as {kind}' if head.index('&mut Vec') < head.index(f': {kind}') else f'x as {kind}, out'
        call = f'{name}({args})'
        for tag, src, invocation in [('a', original, call), ('b', '', 'super::control::push_u64(out, x)'),
                                     ('c', new, call)]:
            modules.append(f'''mod {tag}{i} {{
                {src}
                #[inline(never)]
                pub fn batch(xs: &[u64], out: &mut Vec<u8>) {{
                    for &x in xs {{ {invocation}; out.push(b'\\t'); }}
                }}
            }}''')
        entries.append(f'({kind}::MAX as u64, [a{i}::batch,b{i}::batch,c{i}::batch])')
    modules.append('fn main(){ let args: Vec<_> = std::env::args().collect(); run(&[' +
                   ','.join(entries) + '], args[1].parse().unwrap(),args[2].parse().unwrap()); }')
    return '\n'.join(modules), changes


def summarize(rows):
    ratios = [[row[1] / row[3], row[1] / row[2], row[2] / row[3]] for row in rows]
    medians = [round(statistics.median(col), 4) for col in zip(*ratios)]
    return dict(zip(('packed', 'pairs', 'packed_vs_pairs'), medians),
                q1=round(statistics.quantiles([r[0] for r in ratios], method='inclusive')[0], 4))


def selected(summary):
    return (summary['mixed']['packed'] >= 1.05 and summary['mixed']['q1'] > 1 and
            summary['mixed']['packed_vs_pairs'] > 1 and
            all(summary[m]['packed'] >= 0.95 for m in MODES))


def patch_text(repo, refs, changes, winners):
    files = {path: (old, new) for use, (path, old, new) in zip(winners, changes) if use}
    license_text = (refs / 'BLOOD-LICENSE.txt').read_text()
    for path in list(files):
        lic = str(Path(path).parents[1] / 'BLOOD-LICENSE.txt')
        if (repo / lic).exists():
            if (repo / lic).read_text() != license_text:
                raise ValueError(f'license conflict at {lic}')
        else:
            files[lic] = ('', license_text)
    return ''.join(''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                   'a/' + path if old else '/dev/null', 'b/' + path))
                   for path, (old, new) in files.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path, help='fresh directory outside checkout')
    parser.add_argument('--refs', type=Path, default=HERE.parent / 'ufasta')
    parser.add_argument('--cpu', type=int, required=True)
    parser.add_argument('--patch', action='store_true', help='emit one unified diff for selected helpers')
    parser.add_argument('--rounds', type=int, default=21)
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.output.resolve()
    if args.rounds < 9 or repo == out or repo in out.parents or out.exists():
        parser.error('use >= 9 rounds and a fresh output directory outside the checkout')
    source, changes = generate(repo, args.refs)
    count = 262_144
    samples = [{key: [] for key in MODES} for _ in CASES]
    with tempfile.TemporaryDirectory() as work:
        rust = Path(work) / 'screen.rs'
        rust.write_text(source)
        binary = rust.with_suffix('')
        sp.run(['rustc', *FLAGS, rust, '-o', binary], check=True)
        data = sp.check_output(['taskset', '-c', str(args.cpu), binary, str(count), str(args.rounds)], text=True)
    for line in data.splitlines():
        idx, mode, rnd, order, *ns = line.split()
        bucket = samples[int(idx)][mode]
        if int(rnd) != len(bucket) or sorted(order) != list('012') or len(ns) != 3:
            raise ValueError(line)
        bucket.append([order, *map(int, ns)])
    results = []
    for case, groups in zip(CASES, samples):
        if any(len(rows) != args.rounds for rows in groups.values()):
            raise ValueError('incomplete samples')
        summary = {k: summarize(rows) for k, rows in groups.items()}
        results.append(dict(**case, summary=summary, selected=selected(summary), samples=groups))
        print(case['path'], ' '.join(f"{m}={summary[m]['packed']:.3f}" for m in MODES),
              f"mixed_vs_pairs={summary['mixed']['packed_vs_pairs']:.3f}", 'selected' if selected(summary) else '-')
    winners = [r['selected'] for r in results]
    diff = patch_text(repo, args.refs, changes, winners) if args.patch else ''
    if diff:
        sp.run(['git', 'apply', '--check', '-'], input=diff, cwd=repo, text=True, check=True)
    cpu = next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name'))
    receipt = dict(cpu=cpu, logical_cpu=args.cpu, rustc=sp.check_output(['rustc','-V'],text=True).strip(),
                   flags=FLAGS, count=count, rounds=args.rounds, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   columns=['order', 'original_ns', 'pairs_ns', 'packed_ns'], results=results)
    out.mkdir(parents=True)
    (out / 'results.json').write_text(json.dumps(receipt, separators=(',', ':')) + '\n')
    if diff:
        (out / 'selected.patch').write_text(diff)
    print(f'{sum(winners)} of {len(winners)} selected')


if __name__ == '__main__':
    main()
