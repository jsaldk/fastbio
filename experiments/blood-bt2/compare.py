"""Build three release commands in scratch, compare every output before timing."""
from argparse import ArgumentParser
import hashlib
from itertools import permutations
import json
import os
import random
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
    shutil.copytree(HERE / "native", pkg, ignore=shutil.ignore_patterns(".blood", "target"))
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
            align = root / "src/align.rs"
            raw = align.read_text()
            marker = "    // Fast-path directly in align_se_slices"
            if raw.count(marker) != 1:
                raise RuntimeError("unrecognized align call")
            new = """    if !cfg.local && cfg.threads == 1 && !cfg.norc && !cfg.nofw
        && matches!(cfg.report_mode, ReportMode::Default) {
        return blood_exact(idx, cfg, &sc.fw_seq, &sc.rc_seq, min_score);
    }
"""
            align.write_text(raw.replace(marker, new + marker) + "\n" + (HERE / "exact.rs").read_text())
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
    return timing(result)


def timing(result):
    trials = result["ns"]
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


def single_end(work, ref, reads, repeats, fastq, exact=False):
    # All three commands open exactly the same six stock-built components.
    # Common argv[0] keeps the full @PG line comparable without rewriting it.
    with TemporaryDirectory(dir=work) as trial:
        folder = Path(trial)
        sp.run([work / "stock", "build", "--threads", "1", "-q", ref, "idx"],
               cwd=folder, check=True, timeout=600)
        (folder / ("in.fq" if fastq else "in.fa")).write_bytes(reads)
        cmd = ("-p 1 -x idx -U in.fq -S out.sam" if fastq else
               "-x idx --threads 1 -f -U in.fa --score-min L,0,0 --no-hd --quiet")
        if fastq and exact:
            cmd += " --score-min L,0,0"
        baseline = None
        artifacts = set(folder.iterdir())

        def run(role):
            nonlocal baseline
            start = time.perf_counter_ns()
            cp = sp.run(["bowtie2-fast", *cmd.split()], executable=work / role,
                        cwd=folder, capture_output=True, timeout=600)
            ns = time.perf_counter_ns() - start
            if cp.returncode:
                raise RuntimeError(f"{role} exit {cp.returncode}, stderr {cp.stderr[:400]!r}")
            payload = dict(stdout=cp.stdout, stderr=cp.stderr)
            if fastq:
                output = folder / "out.sam"
                payload["out.sam"] = output.read_bytes()
                output.unlink()
            if set(folder.iterdir()) != artifacts:
                raise RuntimeError("unexpected aligner artifacts")
            if baseline is None:
                baseline = payload
            for key, raw in payload.items():
                if raw != baseline[key]:
                    first = next((i for i, (a, b) in enumerate(zip(raw, baseline[key])) if a != b),
                                 min(len(raw), len(baseline[key])))
                    raise RuntimeError(f"{role} {key} mismatch at {first}: "
                                       f"{digest(raw)} vs {digest(baseline[key])}")
            return ns

        for role in ROLES:
            run(role)
        ns = [{role: run(role) for role in order} for order in list(permutations(ROLES)) * repeats]
        sam = baseline["out.sam" if fastq else "stdout"]
        records = [r.split(b"\t") for r in sam.splitlines() if not r.startswith(b"@")]
        if not records:
            raise RuntimeError("no SAM records")
        return timing(dict(command=cmd, reference_sha256=digest(ref.read_bytes()),
                           input_sha256=digest(reads), matched=True, ns=ns,
                           records=len(records), mapped=sum(not int(r[1]) & 4 for r in records),
                           bytes={k: len(v) for k, v in baseline.items()},
                           sha256={k: digest(v) for k, v in baseline.items()}))


def fq(name, seq, qual=None):
    if qual is None:
        qual = b"I" * len(seq)
    return b"@" + name + b"\n" + seq + b"\n+\n" + qual + b"\n"


def real_inputs(work, source, repeats):
    reads = source.read_bytes()
    fastq = bytearray()
    for entry in reads[1:].split(b"\n>"):
        name, *seq = entry.splitlines()
        fastq += fq(name, b"".join(seq))
    return dict(fasta=single_end(work, source, reads, repeats, False),
                assigned_qualities=single_end(work, source, fastq, repeats, True))


def synthetic(work, seed, repeats):
    # Reproduce the two unpaired workloads from the earlier command trial.
    rng = random.Random(seed)
    seq = "".join(rng.choices("ACGT", k=100_000)).encode()
    ref = work / "ref.fa"
    ref.write_bytes(b">r\n" + seq + b"\n")
    reads = b"".join(fq(f"q{i}".encode(), seq[j:j+75]) for i in range(2000)
                     for j in [rng.randrange(99900)])
    return single_end(work, ref, reads, repeats, True)


def reader_cases(work):
    # Exercise nonzero offsets, a reverse hit, varying qualities, a missing
    # read, and a match across two fragments that must be discarded.
    rng = random.Random(7)
    a, b = [bytes(rng.choices(b"ACGT", k=500)) for _ in range(2)]
    ref = work / "edges.fa"
    ref.write_bytes(b">a\n" + a + b"\n>b\n" + b + b"\n")
    reverse = b[50:125][::-1].translate(bytes.maketrans(b"ACGT", b"TGCA"))
    reads = fq(b"r1/1", a[16:91]) + fq(b"r2/2", reverse, bytes(range(39, 114)))
    matches = single_end(work, ref, reads, 0, True)
    misses = single_end(work, ref, b">no\n" + b"A" * 75 + b"\n>joined\n"
                        + a[-40:] + b[:35] + b"\n", 0, False)
    if matches["mapped"] != 2 or misses["mapped"] != 0:
        raise RuntimeError("unexpected edge alignment count")
    with TemporaryDirectory(dir=work) as trial:
        folder = Path(trial)
        ref.write_bytes(b">a\n" + a + b"\n>b\n" + a + b"\n")
        sp.run([work / "blood", "build", "-q", ref, "idx"], cwd=folder, check=True)
        for raw in [fq(b"r", a[:75]), fq(b"r", b[:75]), fq(b"r", b"N" * 75), reads[:-5]]:
            (folder / "in.fq").write_bytes(raw)
            cmd = "-p 1 -x idx -U in.fq -S out.sam".split()
            cp = sp.run([work / "blood", *cmd], cwd=folder, capture_output=True, timeout=30)
            if cp.returncode == 0 or (folder / "out.sam").exists():
                raise RuntimeError("expected rejection before writing SAM")
    return dict(reverse_and_forward=matches, absent_and_cross_fragment=misses, rejected=4)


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
        report["source_sha256"] = {
            str(f.relative_to(HERE)): digest(f.read_bytes()) for f in
            [Path(__file__).resolve(), HERE / "backport.rs", HERE / "exact.rs",
             *sorted((HERE / "native").glob("*.blood"))]
        }
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        cases = [b">x\nT", b">a\nNATNGNN\n>b\n", b">a name \r\nTTTTT\r\n>b\nTAGt\n",
                 b">x\n" + b"T" * 191, b">x\n" + b"A" * 192, b">x\n" + b"ACGT" * 49]
        for i, raw in enumerate(cases):
            f = work / f"case{i}.fa"
            f.write_bytes(raw)
            compare(work, f, 0, ["-q", "-t", "4", "-o", "2"])
        report["edge_cases"] = len(cases)
        report["reader_cases"] = reader_cases(work)
        report["real"] = compare(work, args.input.resolve(), args.blocks)
        report["stock_reader"] = readback(work, args.input.resolve())
        report["single_end"] = real_inputs(work, args.input.resolve(), args.blocks)
        report["synthetic"] = {seed: synthetic(work, seed, args.blocks) for seed in (17, 42)}
        with args.output.open("x") as f:
            print(json.dumps(report, indent=2), file=f)
        print("PARITY", json.dumps(report))


if __name__ == "__main__":
    main()
