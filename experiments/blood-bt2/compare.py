"""Build three release commands in scratch, compare every output before timing."""
from argparse import ArgumentParser
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess as sp
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROLES = ("stock", "blood", "backport")
ARTIFACTS = {"index" + s + ".bt2" for s in (".1", ".2", ".3", ".4", ".rev.1", ".rev.2")}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build(work):
    version = sp.check_output(["blood", "--version"], text=True).strip()
    if version.split()[:2] != ["blood", "0.0.24"]:
        raise RuntimeError(f"expected Blood 0.0.24, got {version}")
    pkg = work / "native"
    shutil.copytree(HERE / "native", pkg)
    sp.run(["blood", "test"], cwd=pkg, check=True)
    sp.run(["blood", "build", "--release", "-o", work / "blood"], cwd=pkg, check=True)
    root = work / "rust"
    shutil.copytree(REPO / "tools/bowtie2-fast", root, ignore=shutil.ignore_patterns("target"))
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"), RUSTFLAGS="-C target-cpu=x86-64-v3")
    for mode in ("stock", "backport"):
        if mode == "backport":
            src = root / "src/build_index.rs"
            raw = src.read_text()
            old = "let sa = build_sa_parallel(text, &packed, threads);"
            if raw.count(old) != 1:
                raise RuntimeError("unrecognized sort call")
            new = """let sa = if threads == 1 {
        blood_suffixes(text)
    } else {
        build_sa_parallel(text, &packed, threads)
    };"""
            src.write_text(raw.replace(old, new) + "\n" + (HERE / "backport.rs").read_text())
        sp.run(["cargo", "build", "--release", "--locked", "--offline"],
               cwd=root, env=env, check=True)
        shutil.copy2(work / "target/release/bowtie2-fast", work / mode)
    return dict(blood=version, rust=sp.check_output(["rustc", "-V"], text=True).strip(),
                cpu=next((x.split(":")[-1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                          if x.startswith("model name")), "unknown"),
                binaries={name: digest((work / name).read_bytes()) for name in ROLES})


def compare(work, path, repeats, extra=()):
    inputs = digest(path.read_bytes())
    reference = None

    def execute(role):
        nonlocal reference
        with TemporaryDirectory(dir=work) as trial:
            folder = Path(trial)
            args = [work / role, "build", "--threads", "1", *extra, path, "index"]
            start = time.perf_counter_ns()
            p = sp.run(args, cwd=folder, capture_output=True, timeout=600, check=True)
            ns = time.perf_counter_ns() - start
            if {f.name for f in folder.iterdir()} != ARTIFACTS:
                raise RuntimeError(f"{role}: expected exactly six index components")
            payload = {name: (folder / name).read_bytes() for name in sorted(ARTIFACTS)}
            payload.update(stdout=p.stdout, stderr=p.stderr)
            if reference is None:
                reference = payload
            for key, raw in payload.items():
                if reference[key] != raw:
                    raise RuntimeError(f"{role} {key} mismatch: {digest(reference[key])} vs {digest(raw)}")
            return ns

    for role in ROLES:
        execute(role)
    trials = [{role: execute(role) for role in order} for order in list(permutations(ROLES)) * repeats]
    if inputs != digest(path.read_bytes()):
        raise RuntimeError("input changed")
    result = dict(input_sha256=inputs, flags=list(extra), matched=True,
                  sha256={k: digest(v) for k, v in reference.items()},
                  bytes={k: len(v) for k, v in reference.items()}, ns=trials)
    if trials:
        result["median_ms"] = {name: round(statistics.median(t[name] for t in trials) / 1e6, 4)
                               for name in ROLES}
        result["stock_over_candidate"] = {
            name: round(statistics.median(t["stock"]/t[name] for t in trials), 4)
            for name in ROLES[1:]}
    return result


def readback(work, path):
    """Use the stock reader on each builder's output outside timed runs."""
    baseline = None
    for role in ROLES:
        with TemporaryDirectory(dir=work) as trial:
            sp.run([work / role, "build", "--threads", "1", "-q", path, "index"],
                   cwd=trial, check=True, timeout=600)
            run = sp.run([work / "stock", "-x", "index", "--threads", "1", "-f",
                          "-U", path, "--score-min", "L,0,0", "--no-hd", "--quiet"],
                         cwd=trial, check=True, timeout=600, capture_output=True)
            data = (run.stdout, run.stderr)
            if baseline is None:
                baseline = data
            if data != baseline:
                raise RuntimeError(f"stock reader mismatch after {role} build")
    sam = baseline[0]
    if not sam:
        raise RuntimeError("empty SAM")
    records = [r.split(b"\t") for r in sam.splitlines()]
    return dict(records=len(records), mapped=sum(not int(r[1]) & 4 for r in records),
                sha256=digest(sam), bytes=len(sam))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO / "tools/cdhit-fast/tests/data/dna150.fa")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=2)
    args = parser.parse_args()
    if args.blocks < 1 or args.output.exists():
        parser.error("provide a fresh output and at least one block")
    os.environ.update(BLOOD_TOOLCHAIN="local", BLOOD_CPU="x86-64-v3")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        report = build(work)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        cases = [b">x\nT", b">a\nNATNGNN\n>b\n", b">a name \r\nTTTTT\r\n>b\nTAGt\n",
                 b">x\n" + b"T" * 191, b">x\n" + b"A" * 192, b">x\n" + b"ACGT" * 49]
        for i, raw in enumerate(cases):
            f = work / f"case{i}.fa"
            f.write_bytes(raw)
            compare(work, f, 0, ["-q", "-t", "4", "-o", "2"])
        report["edge_cases"] = len(cases)
        report["real"] = compare(work, args.input.resolve(), args.blocks)
        report["stock_reader"] = readback(work, args.input.resolve())
        with args.output.open("x") as f:
            print(json.dumps(report, indent=2), file=f)
        print("PARITY", json.dumps(report))


if __name__ == "__main__":
    main()
