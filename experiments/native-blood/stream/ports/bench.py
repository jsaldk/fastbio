"""Verify standalone FASTA scans before native, paired Swiss-Prot timing."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess as sp
import tempfile

from build import HERE, TOOLS, VARIANTS, guard
from compare import PROTEINS, orders
from qualify import CAP, condition, run, sample_rss, sha, verify
from swiss import derive


def oracle(raw, tool):
    out = bytearray()
    # A '>' in a description is data. Only column one starts a record.
    if not raw.startswith(b'>'):
        raise ValueError('expected FASTA header')
    for record in raw[1:].split(b'\n>'):
        header, *lines = record.splitlines()
        name = header.split()[0]
        seq = b''.join(lines)
        if tool == 'fx2tab':
            out += name + b'\t' + str(len(seq)).encode() + b'\n'
        else:
            out += b'>' + name + b'\n' + seq + b'\n'
    return out


def checks(bins, root):
    embedded = b'>first a > b\r\nAb\r\nCD\r\n>next\t>comment\nZ'
    if (oracle(embedded, 'fx2tab') != b'first\t4\nnext\t1\n'
            or oracle(embedded, 'seq') != b'>first\nAbCD\n>next\nZ\n'):
        raise RuntimeError('header comment regression in test oracle')
    cases = [PROTEINS.read_bytes(), embedded, b'>a\r\nAb\r\nCD\r\n>B\ttext\nZ',
             b'>x\nA\n'*30000, b'>x\n' + b'Aa'*524289,
             b'>' + b'x'*131080 + b'\nA\n']
    for n in (-1, 0, 1):
        for size in (32, 37, 131072, 524288):
            cases.append(b'>x ' + b'c'*(size+n-3) + b'\r\nAa\n>y\nB')
            cases.append(b'>x\n' + b'a'*(size+n-4) + b'\n>y\nZ\n')
    src, out = root/'edge.fa', root/'edge.out'
    for tool in TOOLS:
        programs = [bins/(tool+'-'+k) for k in (*VARIANTS, 'split37')]
        for i, raw in enumerate(cases):
            src.write_bytes(raw)
            expected = oracle(raw, tool)
            for program in programs:
                run([program], src, out, capped=True)
                actual = out.read_bytes()
                if actual != expected:
                    first = next((j for j, (a, b) in enumerate(zip(actual, expected))
                                  if a != b), min(len(actual), len(expected)))
                    raise RuntimeError((program.name, i, 'edge parity', 'offset', first,
                                        'actual bytes', len(actual), 'expected bytes', len(expected)))
        for raw in (b'', b'@id\nA', b'>\nA', b'>x\n', b'>x\n>y\nA', b'>x\nA\r',
                    b'>x\nA>y\n', b'>x\n' + b'a'*60 + b'*'):
            src.write_bytes(raw)
            for program in programs:
                if sp.run([program, src], stdout=sp.DEVNULL, timeout=10).returncode != 64:
                    raise RuntimeError((program.name, 'invalid input accepted'))
        src.write_bytes(b'>id\nA\n')
        with open('/dev/full', 'wb') as sink:
            for program in programs:
                if sp.run([program, src], stdout=sink, timeout=10).returncode != 74:
                    raise RuntimeError('write failure ignored')
    print(len(cases), 'valid and 8 malformed inputs plus write errors per build', flush=True)


def cell(bins, root, tool, control, path, cohort, cache, cycles, cpu, observer):
    cmds = {'rust': control, **{k: [bins/(tool+'-'+k)] for k in VARIANTS}}
    ref, out = root/'rust.out', root/'asm.out'
    run(control, path, ref)
    for k in VARIANTS:
        run(cmds[k], path, out, capped=True)
        verify(out, ref)
    rows, checks, probes = [], [], {}
    for order in orders(cmds, cycles, tool+cohort):
        row = {}
        for key in order:
            checks.append([key, *condition(path, cache)])
            row[key] = run(cmds[key], path, out, bins/'measure')
            verify(out, ref)
        rows.append(row)
    if cohort != 'startup':
        os.sched_setaffinity(0, {observer})
        try:
            for key, cmd in cmds.items():
                probes[key] = []
                for _ in range(3):
                    checks.append([key, *condition(path, cache)])
                    probes[key].append(sample_rss(cmd, path, out, ref, cpu))
        finally:
            os.sched_setaffinity(0, {cpu})
    size = path.stat().st_size
    stats = {}
    for key in cmds:
        ns = median(r[key][0] for r in rows)
        peak = max(r[key][1] for r in rows)
        for sample in probes.get(key, []):
            peak = max(peak, sample['smaps_peak_KiB'] or 0, sample['VmHWM_KiB'] or 0)
        ratios = [r['rust'][0]/r[key][0] for r in rows]
        stats[key] = dict(median_ms=ns/1e6, observed_peak_KiB=peak or None,
                          input_MiB_s=size/2**20*1e9/ns if cohort != 'startup' else None,
                          vs_rust=median(ratios), wins=sum(x > 1 for x in ratios),
                          vs_window=median(r['window'][0]/r[key][0] for r in rows))
    return dict(tool=tool, cohort=cohort, cache=cache, input_bytes=size, input_sha256=sha(path),
                output_sha256=sha(ref), output_bytes=ref.stat().st_size, capped_parity=True,
                cache_checks=checks, trials_ns_peak_KiB=rows, memory_probes=probes, summary=stats)


def main():
    guard()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bin', type=Path)
    p.add_argument('--check-only', action='store_true')
    for flag in ('swiss', 'seqkit', 'seqtk', 'output'):
        p.add_argument('--'+flag, type=Path)
    p.add_argument('--cycles', type=int, default=1)
    args = p.parse_args()
    bins = args.bin.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checks(bins, root)
        if args.check_only:
            return
        if not all((args.swiss, args.seqkit, args.seqtk, args.output)) or args.cycles < 1:
            p.error('supply --swiss --seqkit --seqtk --output and positive cycles')
        if args.output.exists() or len(os.sched_getaffinity(0)) < 2:
            p.error('need unused output path and two allocated CPUs')
        cpu, observer = sorted(os.sched_getaffinity(0))[:2]
        os.sched_setaffinity(0, {cpu})
        controls = {'fx2tab': [args.seqkit.resolve(), 'fx2tab', '-j', '1', '-n', '-i', '-l'],
                    'seq': [args.seqtk.resolve(), '-@', '1', 'seq', '-C', '-l', '0']}
        files = {k: v[0] for k, v in controls.items()}
        files.update({b.name: b for b in bins.iterdir() if b.is_file()})
        hashes = {k: sha(v) for k, v in files.items()}
        full = root/'full.fa'
        with args.swiss.open('rb') as src, full.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1048576)
            dst.flush()
            os.fsync(dst.fileno())
        meta = derive(full, root/'views')
        if sha(args.swiss) != meta['input_sha256']:
            raise RuntimeError('input changed')
        small = root/'one.fa'
        small.write_bytes(b'>id\nACGT\n')
        results = []
        report = dict(job=os.getenv('SLURM_JOB_ID'), kernel=platform.release(), cpu=cpu,
                      observer=observer, binaries=hashes, source=sha(HERE/'fasta.S'),
                      cap_bytes=CAP, manifest=meta, results=results)
        for cohort, path in [('startup', small), ('full', full), ('long', root/'views/long.fa')]:
            before = sha(path)
            with path.open('rb') as src:
                os.fsync(src.fileno())
            for mode in (('warm',) if cohort == 'startup' else ('warm', 'cold')):
                for tool, cmd in controls.items():
                    result = cell(bins, root, tool, cmd, path, cohort, mode,
                                  args.cycles, cpu, observer)
                    if before != result['input_sha256']:
                        raise RuntimeError('private input changed')
                    results.append(result)
                    print(cohort, mode, tool, result['summary']['window-seq'], flush=True)
        if hashes != {k: sha(v) for k, v in files.items()}:
            raise RuntimeError('binary changed')
        with args.output.open('x') as out:
            json.dump(report, out, indent=1, allow_nan=False)
            out.write('\n')
        for result in results:
            for key in VARIANTS:
                peak = result['summary'][key]['observed_peak_KiB']
                if (not peak and result['cohort'] != 'startup') or (peak or 0)*1024 >= 1000000:
                    raise SystemExit('unverified or excessive peak RSS')


if __name__ == '__main__':
    main()
