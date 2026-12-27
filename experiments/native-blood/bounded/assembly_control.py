"""Measure standalone Blood against the assembly sizes command on identical files."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import tempfile

from bench import compare, edges, expected, invoke, write_data


def paired(blood, asm, work, cycles=10):
    if cycles < 1:
        raise ValueError('positive number of AB/BA cycles required')
    hashes = {k: sha256(p.read_bytes()).hexdigest() for k, p in [('blood', blood), ('asm', asm)]}
    if hashes['blood'] == hashes['asm']:
        raise ValueError('distinct executables required')
    path, out = work/'records.fa', work/'index.txt'
    results = []
    checked = 0
    for header in (False, True):
        cmd = {'blood': [blood, '-Hi' if header else '-i'],
               'asm': [asm, '-H', '-i'] if header else [asm, '-i']}
        for raw in edges():
            path.write_bytes(raw)
            truth = expected(raw, header)
            for op in cmd.values():
                invoke(op, path, out)
                compare(out.read_bytes(), truth)
            checked += 1
        for shape in ('tiny', 'medium', 'wrapped', 'long'):
            write_data(path, shape)
            truth = expected(path.read_bytes(), header)
            for op in cmd.values():
                invoke(op, path, out)
                compare(out.read_bytes(), truth)
            trials = []
            for order in [('blood', 'asm'), ('asm', 'blood')] * cycles:
                row = {}
                for name in order:
                    row[name] = invoke(cmd[name], path, out)
                    compare(out.read_bytes(), truth)
                trials.append(row)
            ratio = median(row['asm'] / row['blood'] for row in trials)
            results.append(dict(header=header, shape=shape, speedup_vs_asm=ratio,
                                input_sha256=sha256(path.read_bytes()).hexdigest(),
                                output_sha256=sha256(truth).hexdigest(), trials_ns=trials))
            print(header, shape, ratio, flush=True)
    return dict(edge_cases_per_command=checked, executables=hashes, results=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('blood', 'asm', 'out'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as tmp:
        result = paired(args.blood.resolve(), args.asm.resolve(), Path(tmp))
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
