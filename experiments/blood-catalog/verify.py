"""Audit catalog coverage and benchmark one actual command against a standalone binary."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent


def catalog(repo=None):
    """Refuse drift from the featured table before executing any candidate."""
    root = HERE.parents[1] if repo is None else repo
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Speedups\n")[2].partition("\n## ")[0]
    featured = re.findall(r'href="tools/([a-z0-9-]+)/README\.md"', section)
    with (HERE / "catalog.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    names = [r["tool"] for r in rows]
    if not featured or len(set(names)) != len(names) or sorted(names) != sorted(featured):
        raise ValueError("catalog must match the featured Speedups table")
    for row in rows:
        if row["source"] != f'tools/{row["tool"]}/README.md':
            raise ValueError("unexpected tool source")
    return rows


def audit(repo):
    rows = catalog(repo)
    native = {r["tool"] for r in rows if not r["group"].startswith("Python")}
    listing = subprocess.check_output(["bash", "install.sh", "--list"], cwd=repo, text=True)
    if set(listing.splitlines()) != native:
        raise ValueError("featured native tools differ from the default installer list")
    print(json.dumps(dict(featured=len(rows), native=len(native), python=len(rows)-len(native))))


def fastq(path, n, seed):
    rng = random.Random(seed)
    expected = hashlib.sha256()
    with path.open("wb") as stream:
        for i in range(n):
            name = f"item-{i} label".encode()
            length = rng.choice([1, 45, 59, 60, 61, 75, 120, 151, 201])
            line = b"ACGTN" * ((length+4)//5)
            seq = line[:length]
            stream.write(b"@" + name + b"\n" + seq + b"\n+\n" + b"I"*length + b"\n")
            expected.update(b">" + name + b"\n" + seq + b"\n")
    return expected.hexdigest()


def measure(programs, argv, fixture, expected, repeats):
    rounds = list(itertools.permutations(programs)) * repeats
    random.Random(65).shuffle(rounds)
    samples = []
    for order in rounds:
        row = {}
        for arm in order:
            start = time.perf_counter_ns()
            p = subprocess.run([programs[arm], *argv, fixture], cwd=fixture.parent,
                               capture_output=True, timeout=90)
            row[arm] = time.perf_counter_ns() - start
            if (p.returncode != 0 or p.stderr or hashlib.sha256(p.stdout).hexdigest() != expected):
                raise ValueError(f"{arm} failed parity ({p.returncode})")
        samples.append(row)
    return dict(paired_median=statistics.median(r["stock"]/r["candidate"] for r in samples),
                output_sha256=expected, samples_ns=samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path)
    p.add_argument("--stock-dir", type=Path)
    p.add_argument("--candidate", "--blood", type=Path)
    args = p.parse_args()
    if args.audit:
        audit(args.audit)
    if not args.candidate:
        if not args.audit:
            p.error("specify --audit or --candidate")
        raise SystemExit(0)
    if "puma" in (os.uname().nodename + os.getenv("SLURM_JOB_NODELIST", "")).lower():
        p.error("outside Puma only")
    for tool, argv in [("seqkit-fast", ["fq2fa"]), ("seqtk-fast", ["seq", "-A"])]:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.fq"
            for seed in range(32):
                expected = fastq(src, seed + 1, seed)
                result = subprocess.run([args.candidate.resolve(), *argv, src], check=True, capture_output=True)
                if result.stderr or hashlib.sha256(result.stdout).hexdigest() != expected:
                    raise ValueError("synthetic oracle mismatch")
            for bad in (b"@bad\n", b"@id\nXX\n+\n!\n", b"@x\nX\n-\n!\n"):
                src.write_bytes(bad)
                result = subprocess.run([args.candidate.resolve(), *argv, src], capture_output=True)
                if result.returncode != 1 or result.stdout:
                    raise ValueError("invalid input accepted")
            print(tool, "32 valid + 3 rejection cases passed")
            if args.stock_dir:
                if hasattr(os, "sched_setaffinity"):
                    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
                for seed in (100, 101):
                    expected = fastq(src, 200000, seed)
                    pair = dict(stock=(args.stock_dir / tool).resolve(), candidate=args.candidate.resolve())
                    print(tool, seed, json.dumps(measure(pair, argv, src, expected, 6)))
