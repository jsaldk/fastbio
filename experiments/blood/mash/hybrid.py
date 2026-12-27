"""Recheck Mash's single-digit fast path with the shared decimal harness."""
import argparse
import hashlib
import json
import subprocess as sp
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent.parent
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--cpu', type=int, required=True)
    cli.add_argument('--decimal', type=Path, default=root / 'decimal')
    cli.add_argument('--refs', type=Path, default=root / 'ufasta')
    cli.add_argument('--variant', choices=['guard', 'forced', 'separate', 'u32'], default='guard')
    args = cli.parse_args()
    repo, out = args.repo.resolve(), args.output.resolve()
    if out.exists() or out == repo or repo in out.parents:
        cli.error('choose a fresh output directory outside the checkout')

    sys.path.insert(0, str(args.decimal.resolve()))
    import run as screen

    case, = [c for c in screen.CASES if c['path'] == 'tools/mash-fast/src/math.rs']
    screen.CASES = [case]
    source, _ = screen.generate(repo, args.refs)
    _, original = screen.checked_source(repo, case)
    # Keep the exact existing v < 10 branch, including its early return.
    guard = original.split('    let mut buf', 1)[0].split('{\n', 1)[1]
    call = '    packed_decimal::push_u64(out, v as u64);'
    if source.count(call) != 1 or 'if v < 10' not in guard:
        raise ValueError('unexpected helper layout')
    source = source.replace(call, guard + call)
    if args.variant in ('forced', 'separate'):
        old, new = {
            'forced': ('#[inline]\npub fn push_u32(v:', '#[inline(always)]\npub fn push_u32(v:'),
            'separate': ('    #[inline]\n    pub fn push_u64(out: &mut Vec<u8>, v: u64)',
                         '    #[inline(never)]\n    pub fn push_u64(out: &mut Vec<u8>, v: u64)'),
        }[args.variant]
        if source.count(old) != 1:
            raise ValueError('unexpected helper header')
        source = source.replace(old, new)
    elif args.variant == 'u32':
        # u32 tops out at 42 full 100-million groups plus a residual block.
        def specialize(s):
            start = s.index('    /// Append the decimal digits')
            stop = s.index('\n}', start)
            small = '''    #[inline]
    pub fn push_large(out: &mut Vec<u8>, v: u32) {
        if v < 100_000_000 {
            decimal_head(out, u64::from(v));
        } else {
            decimal_head(out, u64::from(v / 100_000_000));
            out.extend_from_slice(&decimal_block(v % 100_000_000).to_le_bytes());
        }
    }'''
            return (s[:start] + small + s[stop:]).replace(call, '    packed_decimal::push_large(out, v);')
        source = specialize(source)
    count, rounds = 262_144, 41
    runs = []
    with tempfile.TemporaryDirectory() as work:
        rust = Path(work) / 'hybrid.rs'
        binary = rust.with_suffix('')
        rust.write_text(source)
        sp.run(['rustc', *screen.FLAGS, rust, '-o', binary], check=True)
        for i in range(2):
            data = sp.check_output(['taskset', '-c', str(args.cpu), binary,
                                    str(count), str(rounds)], text=True)
            samples = {key: [] for key in screen.MODES}
            for line in data.splitlines():
                idx, mode, rnd, order, *ns = line.split()
                if idx != '0' or int(rnd) != len(samples[mode]) or sorted(order) != list('012') or len(ns) != 3:
                    raise ValueError(line)
                samples[mode].append([order, *map(int, ns)])
            if any(len(rows) != rounds for rows in samples.values()):
                raise ValueError('incomplete trial')
            summary = {k: screen.summarize(rows) for k, rows in samples.items()}
            ok = screen.selected(summary)
            runs.append(dict(summary=summary, selected=ok, samples=samples))
            print(i + 1, ' '.join(f"{m}={stats['packed']:.4f}" for m, stats in summary.items()),
                  f"mixed_vs_pairs={summary['mixed']['packed_vs_pairs']:.4f} selected={ok}")
    cpu = next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name'))
    receipt = dict(cpu=cpu, logical_cpu=args.cpu, rustc=sp.check_output(['rustc', '-V'], text=True).strip(),
                   original=case, flags=screen.FLAGS, count=count, rounds=rounds,
                   source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   columns=['order', 'original_ns', 'pairs_ns', 'packed_ns'], runs=runs)
    out.mkdir(parents=True)
    (out / 'results.json').write_text(json.dumps(receipt, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
