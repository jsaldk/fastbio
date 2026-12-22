"""Fresh Python processes, matched CLI, alternating run order and PDB output."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('pdb', type=Path)
parser.add_argument('-n', type=int, default=5)
opts = parser.parse_args()
if opts.n < 1:
    parser.error('at least one measured pair required')
pdb = opts.pdb.resolve(strict=True)
wrapper = Path(__file__).resolve().parents[2] / 'wrappers' / 'propka-fast'
commands = [[sys.executable, '-m', 'propka'], [str(wrapper)]]
runs = [[], []]
with tempfile.TemporaryDirectory() as tmp:
    file = Path(tmp) / (pdb.stem + '.pka')
    for i in range(opts.n):
        for enabled in ((0, 1) if i % 2 == 0 else (1, 0)):
            file.unlink(missing_ok=True)
            start = time.perf_counter_ns()
            subprocess.run([*commands[enabled], '-q', str(pdb)], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            runs[enabled].append((time.perf_counter_ns() - start) / 1e6)
            if i == 0 and not enabled:
                reference = file.read_bytes()
            if file.read_bytes() != reference:
                raise RuntimeError(f'{pdb.name}, round {i}, fast={enabled}: parity failed')
ref, opt = map(statistics.median, runs)
print(json.dumps(dict(name=pdb.stem, reference_ms=runs[0], candidate_ms=runs[1],
                      median_reference_ms=ref, median_candidate_ms=opt,
                      matched_files=True, speedup=ref/opt), indent=2))
