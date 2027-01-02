"""Build three separate executables, verify every payload and time complete commands."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import os
import shutil
import statistics
import subprocess as sp
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CASES = {
    "gffread": ("input -T -o output.gtf", ["output.gtf"]),
    "trimmomatic": ("SE -threads 1 -phred33 -trimlog log.txt input output.fq MINLEN:1",
                    ["output.fq", "log.txt"]),
    "mummer": ("delta-filter input", []),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(name, work):
    src = work / "package"
    shutil.copytree(HERE / name, src)
    sp.run(["blood", "test"], cwd=src, check=True)
    sp.run(["blood", "build", "--release", "-o", work / "blood"], cwd=src, check=True)
    sp.run(["rustc", "--edition=2021", "-C", "overflow-checks=yes", "-O",
            src / "backport.rs", "-o", work / "backport"], check=True)
    crate = name + "-fast"
    shutil.copytree(REPO / "tools" / crate, work / "original",
                    ignore=shutil.ignore_patterns("target"))
    sp.run(["cargo", "build", "--release", "--bin", crate], cwd=work / "original",
           env=dict(os.environ, CARGO_TARGET_DIR=str(work / "target")), check=True)
    shutil.copy2(work / "target/release" / crate, work / "stock")
    return digest((work / "original/Cargo.lock").read_bytes())


def compare(work, name, source, repeat, alternate=False):
    data = source.read_bytes()
    if not data:
        raise ValueError("empty input")
    (work / "input").write_bytes(data)
    command, outputs = CASES[name]
    if alternate:
        command = {"trimmomatic": command.replace("MINLEN:1", "MINLEN:90"),
                   "mummer": "delta-filter -l 3000 -i 96 input",
                   "gffread": command}[name]
    def invoke(variant):
        for file in outputs:
            (work / file).unlink(missing_ok=True)
        start = time.perf_counter_ns()
        p = sp.run([name + "-fast", *command.split()], executable=work / variant,
                   cwd=work, capture_output=True, timeout=120, check=True)
        elapsed = time.perf_counter_ns() - start
        result = [p.stdout, p.stderr] + [(work / file).read_bytes() for file in outputs]
        if not any(result[:1] + result[2:]):
            raise ValueError("empty result")
        return elapsed, result

    variants = ["stock", "blood", "backport"]
    expected = invoke("stock")[1]
    def check(v):
        ns, result = invoke(v)
        for label, x, y in zip(["stdout", "stderr", *outputs], expected, result, strict=True):
            if x != y:
                raise ValueError(f"{name} {v} mismatch in {label}: {len(x)} vs {len(y)}, "
                                 f"{digest(x)} vs {digest(y)}")
        return ns

    for v in variants:
        check(v)
    rows = [{v: check(v) for v in order} for _ in range(repeat)
            for order in itertools.permutations(variants)]
    return dict(tool=name, command=command, input_bytes=len(data), input_sha256=digest(data),
                output_sha256={k: digest(v) for k, v in zip(["stdout", "stderr", *outputs], expected)},
                median_ms={v: statistics.median(r[v] for r in rows) / 1e6 for v in variants},
                speedup={v: statistics.median(r["stock"] / r[v] for r in rows) for v in variants},
                rows_ns=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CASES)
    parser.add_argument("input", type=Path)
    parser.add_argument("--extra", type=Path, help="second input with alternate filter settings")
    parser.add_argument("--repeat", type=int, default=3, help="cycles of all six orders")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        lock = build(args.name, work)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        print("RECORD", json.dumps(dict(lock=lock, **compare(work, args.name, args.input, args.repeat))))
        if args.extra:
            other = compare(work, args.name, args.extra, args.repeat, alternate=True)
            print("RECORD", json.dumps(dict(lock=lock, **other)))
