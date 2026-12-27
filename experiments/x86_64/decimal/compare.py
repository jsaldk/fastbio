"""Reproduce the handwritten x86-64 decimal comparison without downloads."""
import argparse
import hashlib
import json
import statistics
import subprocess as sp
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOOD = HERE.parents[1] / 'blood'
ADAPTER = """
extern "C" { fn fb_tabbed(dst: *mut u8, src: *const u64, count: usize) -> usize; }
#[inline(never)]
fn assembly(xs: &[u64], out: &mut Vec<u8>) {
    let len = out.len();
    let space = xs.len().checked_mul(21).unwrap();
    out.reserve(space);
    // SAFETY: disjoint slices, 21 spare bytes per input, full-width input,
    // initialized output ending in a tab. fb_tabbed does not retain pointers.
    unsafe {
        let n = fb_tabbed(out.as_mut_ptr().add(len), xs.as_ptr(), xs.len());
        assert!(n <= space);
        out.set_len(len + n);
    }
}
"""

SCALAR = """
extern "C" { fn fb_u64(dst: *mut u8, value: u64) -> usize; }
#[inline(never)]
fn assembly(xs: &[u64], out: &mut Vec<u8>) {
    for &x in xs {
        let start = out.len();
        out.reserve(20);
        // SAFETY: fb_u64 writes 1..=20 initialized bytes into spare capacity.
        unsafe {
            let n = fb_u64(out.as_mut_ptr().add(start), x);
            assert!((1..=20).contains(&n));
            out.set_len(start + n);
        }
        out.push(b'\\t');
    }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpu', type=int, required=True)
    parser.add_argument('--screen', type=Path, default=BLOOD / 'decimal')
    parser.add_argument('--refs', type=Path, default=BLOOD / 'ufasta')
    parser.add_argument('--scalar', action='store_true', help='call the scalar ABI once per number')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a fresh output file')
    sys.path.insert(0, str(args.screen.resolve()))
    import run as screen

    source, _ = screen.generate(args.repo, args.refs)
    # Values from the shared harness are already bounded to the helper's width.
    # No narrowing step or unsafe pointer is needed at the caller.
    for i in range(len(screen.CASES)):
        source = source.replace(f',b{i}::batch,', ',assembly,')
    if source.count(',assembly,') != len(screen.CASES):
        raise ValueError('unexpected benchmark layout')
    source = '#![allow(dead_code)]\n' + (SCALAR if args.scalar else ADAPTER) + source
    count, rounds = 262_144, 21
    pinned = ['taskset', '-c', str(args.cpu)]
    asm = [HERE / 'decimal.S', HERE / 'batch.S']
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        sp.run(['cc', '-O2', '-Wall', '-Wextra', '-Werror', HERE / 'check.c', *asm,
                '-o', work / 'check'], check=True)
        passed = sp.check_output(pinned + [work / 'check'], text=True).strip()
        print(passed, flush=True)
        obj = work / 'decimal.o'
        sp.run(['cc', '-nostdlib', '-r', *asm, '-o', obj], check=True)
        rust = work / 'bench.rs'
        rust.write_text(source)
        binary = work / 'bench'
        sp.run(['rustc', *screen.FLAGS, '-C', f'link-arg={obj}', rust, '-o', binary], check=True)
        results = []
        for trial in range(2):
            samples = [{key: [] for key in screen.MODES} for _ in screen.CASES]
            data = sp.check_output(pinned + [binary, str(count), str(rounds)], text=True)
            for line in data.splitlines():
                idx, mode, rnd, order, *ns = line.split()
                rows = samples[int(idx)][mode]
                if int(rnd) != len(rows) or sorted(order) != list('012') or len(ns) != 3:
                    raise ValueError(line)
                rows.append([order, *map(int, ns)])
            run = []
            for case, groups in zip(screen.CASES, samples):
                if any(len(rows) != rounds for rows in groups.values()):
                    raise ValueError('incomplete samples')
                summary = {}
                for mode, rows in groups.items():
                    def ratio(a, b):
                        return round(statistics.median(r[a] / r[b] for r in rows), 4)
                    summary[mode] = dict(asm=ratio(1, 2), packed=ratio(1, 3), asm_vs_packed=ratio(3, 2))
                run.append(dict(path=case['path'], summary=summary, samples=groups))
                print(trial + 1, case['path'], *(f"{v['asm']:.3f}" for v in summary.values()),
                      f"vs packed {summary['mixed']['asm_vs_packed']:.3f}", flush=True)
            results.append(run)
    cpu = next(l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines()
               if l.startswith('model name'))
    receipt = dict(mode='scalar' if args.scalar else 'batch', cpu=cpu, logical_cpu=args.cpu, rustc=sp.check_output(['rustc','-V'],text=True).strip(),
                   cc=sp.check_output(['cc','--version'],text=True).splitlines()[0], check=passed,
                   flags=screen.FLAGS, count=count, rounds=rounds, harness_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in asm + [HERE / 'check.c']},
                   columns=['order','original_ns','asm_ns','packed_ns'], trials=results)
    with args.output.open('x') as out:
        json.dump(receipt, out, separators=(',', ':'))
        out.write('\n')


if __name__ == '__main__':
    main()
