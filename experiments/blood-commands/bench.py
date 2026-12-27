"""Time complete independent executables. Reject output drift before scoring."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess as sp
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DNA = ROOT / "tools/cdhit-fast/tests/data/dna150.fa"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(argv, cwd):
    t = time.perf_counter_ns()
    result = sp.run(argv, cwd=cwd, capture_output=True, timeout=120)
    dt = time.perf_counter_ns() - t
    if result.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} exit {result.returncode} {result.stderr[:250]!r}")
    return dt, (result.stdout, result.stderr)


def compare(tool, commands, cwd, files=()):
    ref = None
    samples = []
    orders = list(itertools.permutations(commands))
    for order in [tuple(commands)] + orders * 2:
        row = {}
        for variant in order:
            for f in files:
                (cwd / f).unlink(missing_ok=True)
            row[variant], data = run(commands[variant], cwd)
            data += tuple((cwd / f).read_bytes() for f in files)
            if ref is None:
                if not data[0] and not any(data[2:]):
                    raise ValueError("empty workload")
                ref = data
            if data != ref:
                for kind, a, b in zip(("stdout", "stderr", *files), ref, data):
                    if a != b:
                        at = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                        raise ValueError(f"{variant} {kind} mismatch at {at}, lengths {len(a)}, {len(b)}")
        samples.append(row)
    samples = samples[1:]
    speeds = {k: round(statistics.median(r["stock"] / r[k] for r in samples), 5) for k in commands}
    times = {k: round(statistics.median(r[k] for r in samples) / 1e6, 5) for k in commands}
    print("RESULT " + json.dumps(dict(tool=tool, median_ms=times, speed=speeds,
          hashes=list(map(digest, ref)), sizes=list(map(len, ref)), paired_ns=samples)), flush=True)


def benchmark(tool, source):
    stock = Path(os.environ["STOCK"]).resolve()
    blood = Path(os.environ["BLOOD_BIN"]).resolve()
    port = Path(os.environ["BACKPORT"]).resolve()
    if len({digest(p.read_bytes()) for p in (stock, blood, port)}) != 3:
        raise ValueError("expected three distinct binaries")
    print("input", digest(source.read_bytes()), "binaries", *(digest(p.read_bytes()) for p in (stock,blood,port)))
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        extra = []
        files = []
        if tool == "blastmask":
            args = ["--program", "dustmasker", "-in", source, "-t", "1"]
        elif tool == "windowmasker":
            run([stock, "-mk_counts", "-in", source, "-out", "hist", "-sformat", "ascii", "-t", "1"], cwd)
            extra = ["hist"]
            args = ["-ustat", "hist", "-in", source, "-t", "1"]
        elif tool == "snap":
            args = ["index", source, ".", "-t", "1", "--simd", "scalar"]
            files = ["snap_fast.idx"]
        elif tool == "kaiju":
            args = ["mkbwt", "-n", "1", "-a", "DNA", "-o", "index", source]
            files = ["index.bwt", "index.sa"]
        elif tool == "sga":
            args = ["preprocess", source]
        else:
            raise ValueError(tool)
        commands = {"stock": [stock,*args], "blood": [blood,tool,source,*extra],
                    "backport": [port,tool,source,*extra]}
        compare(tool,commands,cwd,files)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    benchmark(sys.argv[1], Path(sys.argv[2]).resolve() if len(sys.argv)>2 else DNA)
