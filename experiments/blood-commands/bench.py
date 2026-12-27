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


def compare(tool, commands, cwd, files, evidence):
    initial = set(cwd.iterdir())
    expected = initial | {cwd / name for name in files}
    ref = None
    samples = []
    orders = list(itertools.permutations(commands))
    for order in [tuple(commands)] + orders * 2:
        row = {}
        for variant in order:
            for f in files:
                (cwd / f).unlink(missing_ok=True)
            row[variant], data = run(commands[variant], cwd)
            if set(cwd.iterdir()) != expected:
                raise ValueError(f"{variant} changed the expected file set")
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
    record = dict(tool=tool, median_ms=times, speed=speeds, **evidence,
                  exit_code=0, outputs=["stdout", "stderr", *files],
                  hashes=list(map(digest, ref)), sizes=list(map(len, ref)), paired_ns=samples)
    if tool == "kaijup":
        record["hits"] = sum(line.startswith(b"C\t") for line in ref[2].splitlines())
        record["queries"] = len(ref[2].splitlines())
    print("RESULT " + json.dumps(record), flush=True)


def benchmark(tool, source, reference=None):
    stock = Path(os.environ["STOCK"]).resolve()
    blood = Path(os.environ["BLOOD_BIN"]).resolve()
    port = Path(os.environ["BACKPORT"]).resolve()
    hashes = [digest(p.read_bytes()) for p in (stock, blood, port)]
    if len(set(hashes)) != 3:
        raise ValueError("expected three distinct binaries")
    evidence = dict(input_sha256=digest(source.read_bytes()), binaries=hashes)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        files = []
        if tool == "blastmask":
            args = ["--program", "dustmasker", "-in", source, "-t", "1"]
        elif tool == "windowmasker":
            run([stock, "-mk_counts", "-in", source, "-out", "hist", "-sformat", "ascii", "-t", "1"], cwd)
            evidence["histogram_sha256"] = digest((cwd / "hist").read_bytes())
            args = ["-ustat", "hist", "-in", source, "-t", "1"]
        elif tool == "kaijup":
            if reference is None:
                raise ValueError("kaijup requires a reference FASTA")
            evidence["reference_sha256"] = digest(reference.read_bytes())
            run([stock, "mkbwt", "-n", "1", "-a", "ACDEFGHIKLMNPQRSTVWY",
                 "-o", "db", reference], cwd)
            run([stock, "mkfmi", "db"], cwd)
            evidence["database_sha256"] = digest((cwd / "db.fmi").read_bytes())
            args = ["kaijup", "-a", "mem", "-f", "db.fmi", "-i", source, "-z", "1", "-o", "out.txt"]
            files = ["out.txt"]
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
        if tool in {"windowmasker", "blastmask"}:
            args[-2:-2] = ["-out", "out.txt"]
            files = ["out.txt"]
        mode = "kaiju" if tool == "kaijup" else tool
        commands = {"stock": [stock, *args], "blood": [blood, mode, *args],
                    "backport": [port, mode, *args]}
        compare(tool, commands, cwd, files, evidence)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    tool, *paths = sys.argv[1:]
    if paths:
        benchmark(tool, *(Path(p).resolve() for p in paths))
    elif tool == "kaijup":
        sample = ROOT / "tools/clustalo-fast/tests/data/hemo100.fa"
        rows = sample.read_bytes().split(b">")[1:]
        assert len(rows) == 100
        print("hemo100", digest(sample.read_bytes()))
        with tempfile.TemporaryDirectory() as tmp:
            ref, query = (Path(tmp) / s for s in ["ref.fa", "query.fa"])
            for part, file in [(rows[:50], ref), (rows[50:], query)]:
                file.write_bytes(b"".join(b">" + r for r in part))
            benchmark(tool, query, ref)
            benchmark(tool, sample, sample)
    else:
        benchmark(tool, DNA)
