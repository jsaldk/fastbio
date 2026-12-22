"""Recompute paired CPU speed and strict per-group parity on upstream fixtures."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import propka_fast as fast

CASES = {
    '1FTJ-Chain-A': (), '1HPX': (), '3SGB': (), '4DFR': (),
    '3SGB-subset': ('--titrate_only', 'E:17,E:18,E:19,E:29,E:44,E:45,E:46,E:118,E:119,E:120,E:139'),
    '1HPX-warn': (), 'sample-issue-140': (),
}


def snapshot(mol):
    rows = []
    for name in [*mol.conformation_names, 'AVR']:
        for g in mol.conformations[name].groups:
            atoms = g.atom
            identity = (name, atoms.chain_id, atoms.res_num, atoms.icode, g.label, g.type)
            det = [(k, d.group.label, d.value) for k, entries in g.determinants.items() for d in entries]
            rows.append((identity, g.titratable, g.pka_value, g.num_volume,
                         g.buried, g.energy_volume, g.energy_local, det))
    return rows


def case(src, opts, dll, n):
    runs = [[], []]
    file = Path(src.stem + '.pka')
    for i in range(n + 1):
        for enabled in ((0, 1) if i % 2 == 0 else (1, 0)):
            gc.collect()
            file.unlink(missing_ok=True)
            with fast.accelerated(dll) if enabled else nullcontext():
                start = time.perf_counter_ns()
                mol = fast.run.single(str(src), ('-q', *opts))
                elapsed = (time.perf_counter_ns() - start) / 1e6
            if i:
                runs[enabled].append(round(elapsed, 4))
            state = snapshot(mol), file.read_bytes()
            if i == 0 and not enabled:
                reference = state
                sites = len(mol.conformations['AVR'].get_titratable_groups())
            if state != reference:
                raise RuntimeError(f'{src.name}, round {i}, fast={enabled}: parity failed')
            del mol
    ref, opt = map(statistics.median, runs)
    return dict(name=src.stem, sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                titratable_AVR=sites, groups=len(reference[0]), strict_match=True,
                reference_ms=runs[0], candidate_ms=runs[1],
                median_reference_ms=ref, median_candidate_ms=opt, speedup=ref/opt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdb_dir', type=Path)
    parser.add_argument('-n', type=int, default=5)
    opts = parser.parse_args()
    if opts.n < 1:
        parser.error('at least one measured pair required')
    here = Path.cwd()
    root = opts.pdb_dir.resolve()
    logging.disable(logging.CRITICAL)
    fast.check_core()
    dll = fast.load_kernels()
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            for name, args in CASES.items():
                records.append(case(root / f'{name}.pdb', args, dll, opts.n))
        finally:
            os.chdir(here)
    print(json.dumps(dict(propka=fast.COMMIT, python=platform.python_version(),
                          platform=platform.machine(), paired_repeats=opts.n,
                          cases=records), indent=2))


if __name__ == '__main__':
    main()
