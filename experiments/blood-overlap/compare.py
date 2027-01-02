"""Time complete exact overlap CLIs and reject any output divergence."""
from pathlib import Path
import argparse
import gzip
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
VARIANTS = "stock", "blood", "backport"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(work):
    package = work / "sgablood"
    shutil.copytree(HERE / "sgablood", package)
    sp.run(["blood", "lint"], cwd=package, check=True)
    sp.run(["blood", "test"], cwd=package, check=True)
    sp.run(["blood", "build", "--release", "-o", work / "blood"], cwd=package, check=True)
    sp.run(["rustc", "--edition=2021", "-C", "overflow-checks=yes", "-O",
            HERE / "backport.rs", "-o", work / "backport"], check=True)
    crate = work / "original"
    shutil.copytree(REPO / "tools/sga-fast", crate, ignore=shutil.ignore_patterns("target"))
    sp.run(["cargo", "build", "--release", "--bin", "sga-fast"], cwd=crate,
           env=dict(os.environ, CARGO_TARGET_DIR=str(work / "target")), check=True)
    shutil.copy2(work / "target/release/sga-fast", work / "stock")
    return digest((crate / "Cargo.lock").read_bytes())


def inspect(data):
    counts = []
    pos = 0
    while pos < len(data):
        if data[pos + 12:pos + 16] != b"SG\x04\x00":
            raise ValueError(f"missing SG extra field at offset {pos}")
        size = int.from_bytes(data[pos + 16:pos + 20], "little")
        if size < 28 or pos + size > len(data):
            raise ValueError("invalid SG size")
        member = gzip.decompress(data[pos:pos + size])
        counts.append([member.count(tag) for tag in (b"HT\t", b"VT\t", b"ED\t")])
        pos += size
    return counts


def compare(work, file, data, minimum, repeat):
    if not data:
        raise ValueError("empty input")
    (work / file).write_bytes(data)
    command = f"overlap -m {minimum} -t 1 {file}"
    output = work / "input.asqg.gz"

    def invoke(variant):
        output.unlink(missing_ok=True)
        start = time.perf_counter_ns()
        p = sp.run(["sga-fast", *command.split()], executable=work / variant,
                   cwd=work, capture_output=True, timeout=120)
        elapsed = time.perf_counter_ns() - start
        if p.returncode:
            raise RuntimeError(f"{variant} {p.returncode} {p.stderr[:500]!r}")
        return elapsed, (p.stdout, p.stderr, output.read_bytes())

    expected = invoke("stock")[1]
    counts = inspect(expected[-1])
    if not counts or counts[0][0] != 1 or counts[0][1] == 0:
        raise ValueError(f"missing ASQG header or vertices {counts}")
    if file.startswith("input.fq") and sum(row[2] for row in counts) == 0:
        raise ValueError("expected real edges in the second input")

    def check(v):
        ns, result = invoke(v)
        for label, x, y in zip(["stdout", "stderr", output.name], expected, result, strict=True):
            if x != y:
                extra = ""
                if label == output.name:
                    extra = f" decompressed match = {gzip.decompress(x) == gzip.decompress(y)}"
                raise ValueError(f"{v} mismatch in {label}: {len(x)} vs {len(y)}, "
                                 f"{digest(x)} vs {digest(y)}{extra}")
        return ns

    for v in VARIANTS:
        check(v)
    rounds = [{v: check(v) for v in order} for _ in range(repeat)
              for order in itertools.permutations(VARIANTS)]
    ms = {v: statistics.median(row[v] for row in rounds) / 1e6 for v in VARIANTS}
    return dict(tool="sga-fast", command=command, input_bytes=len(data), input_sha256=digest(data),
                output_sha256=digest(expected[-1]), output_bytes=len(expected[-1]),
                members_ht_vt_ed=counts, median_ms=ms,
                speedup={v: ms["stock"] / ms[v] for v in VARIANTS}, samples_ns=rounds)


def check_reverse_coordinates(work):
    # A tiny text-only regression case, excluded from all timings.
    fixture = (b">a comment\r\n" + b"A" * 16 + b"\r\n>b\r\n" + b"T" * 15 +
               b"\r\n>ambig\r\n" + b"N" * 15 + b"\r\n")
    (work / "toy.fa").write_bytes(fixture)
    output = work / "toy.asqg.gz"
    files = []
    for v in VARIANTS:
        output.unlink(missing_ok=True)
        p = sp.run([work / v, "overlap", "--exact", "-x", "-m", "1", "toy.fa"],
                   cwd=work, capture_output=True, timeout=10, check=True)
        files.append((p.stdout, p.stderr, output.read_bytes()))
    if len(set(files)) != 1:
        raise ValueError("reverse coordinate test mismatch")
    edges = [s for s in gzip.decompress(files[0][2]).splitlines() if s.startswith(b"ED\t")]
    if edges != [b"ED\ta b 1 15 16 0 14 15 1 0", b"ED\ta b 0 14 16 0 14 15 1 0"]:
        raise ValueError(f"reverse coordinates {edges!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("fastq", type=Path)
    parser.add_argument("--repeat", type=int, default=3, help="cycles of all six orders")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        lock = build(work)
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        check_reverse_coordinates(work)
        fq = args.fastq.read_bytes()
        for file, data, minimum in [("input.fa", args.fasta.read_bytes(), 40),
                                    ("input.fq", fq, 40),
                                    ("input.fq.gz", gzip.compress(fq, mtime=0), 15)]:
            row = compare(work, file, data, minimum, args.repeat)
            print("RECORD", json.dumps(dict(cpu=cpu, lock_sha256=lock, **row)), flush=True)


if __name__ == "__main__":
    main()
