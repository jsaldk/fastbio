"""Paired CPU-only wall times, including PDB conversion and output.

Use the stock easy-search contract for both builds. Pin a single core to
avoid varying the stock row order between runs. Never sort or round rows.
"""
from pathlib import Path
import hashlib
import json
import os
import statistics
import subprocess as sp
import tempfile
import time

from check_align import arguments

ROOT = Path(__file__).resolve().parent / "build"
DATA = ROOT / "stock"


def test(kind, name, query, target):
    q, t = DATA / query, DATA / target
    ref = DATA / name / "bin" / name
    assembly = "foldseek-pdb" if kind == "ss" else "mmseqs-align"
    times = {key: [] for key in ("stock", "base", "wrap")}
    expected = None
    for i in range(10):
        for key in (list(times) if i % 2 == 0 else list(reversed(times))):
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                out = Path(folder) / "hits.tsv"
                if key == "stock":
                    cmd = [ref, "easy-search", q, t, out, Path(folder)/"tmp",
                           *arguments(kind, 1, 300, 1)]
                else:
                    exe = ROOT / "contract" / key / assembly
                    if kind == "ss":
                        cmd = [exe, "1", "300", "30", "1", q, t]
                    else:
                        cmd = [exe, q, t, "1", "300", "15", "1"]
                with open(os.devnull if key == "stock" else out, "wb") as stream:
                    start = time.perf_counter_ns()
                    sp.run(cmd, stdout=stream, check=True)
                    elapsed = (time.perf_counter_ns()-start)/1e9
                hits = out.read_bytes()
                if not hits or not hits.endswith(b"\n"):
                    raise ValueError(f"{name} missing or partial output")
                if expected is None:
                    expected = hits
                elif hits != expected:
                    raise AssertionError((name, key, i, "output differs from first stock run"))
                if i >= 2:
                    times[key].append(elapsed)
    # Keep instrumentation outside all of the paired times. Counters are
    # monotonic wall time for disjoint main-thread regions, in nanoseconds.
    if kind == "aa":
        exe = ROOT / "contract" / "profile" / assembly
        for rep in range(3):
            run = sp.run([exe, q, t, "1", "300", "15", "1"], capture_output=True, check=True)
            if run.stdout != expected:
                raise ValueError("profile output differs from stock")
            elapsed, screen, reduce, align, report = map(int, run.stderr.split())
            rest = elapsed - screen - reduce - align - report
            if elapsed <= 0 or min(screen, reduce, align, report, rest) < 0:
                raise ValueError("invalid phase counters")
            print("WRAP PROFILE", json.dumps(dict(repeat=rep, total_ns=elapsed,
                  prefilter_ns=screen, reduce_ns=reduce, gapped_ns=align,
                  output_ns=report, other_ns=rest)), flush=True)

    def ratio(key):
        return statistics.median(a/b for a,b in zip(times[key],times["wrap"]))
    print("WRAP STOCK", json.dumps(dict(name=name, rows=expected.count(b"\n"),
          sha256=hashlib.sha256(expected).hexdigest(), pairs=len(times["stock"]),
          seconds={k: statistics.median(v) for k,v in times.items()},
          vs_stock=ratio("stock"), vs_base=ratio("base"), raw=times)), flush=True)


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    test("ss", "foldseek", "panel0.pdb", "panel1.pdb")
    test("aa", "mmseqs", "queries.fa", "DB.fasta")
