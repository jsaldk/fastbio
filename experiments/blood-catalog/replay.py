"""Measure exact command parity for trusted local executables and fixtures."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile
import time

from verify import catalog


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(root):
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not (p.is_dir() or p.is_file()):
            raise ValueError(f"unsupported fixture entry {p}")
        result[p.relative_to(root).as_posix()] = (
            p.stat().st_mode, None if p.is_dir() else digest(p))
    return result


def trial(binary, args, data, pristine, seconds):
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d) / "case"
        shutil.copytree(data, wd, symlinks=True)
        if snapshot(wd) != pristine:
            raise RuntimeError("unstable input")
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            started = time.perf_counter_ns()
            p = subprocess.run([binary, *args], cwd=wd, stdin=subprocess.DEVNULL,
                               stdout=stdout, stderr=stderr, timeout=seconds)
            elapsed = time.perf_counter_ns() - started
            if p.returncode:
                raise RuntimeError(f"{binary.name} failed with code {p.returncode}")
            stdout.seek(0)
            stderr.seek(0)
            outputs = [hashlib.file_digest(f, "sha256").hexdigest() for f in (stdout, stderr)]
        return elapsed, dict(code=p.returncode, streams=outputs, files=snapshot(wd))


def run(tool, programs, argv, fixture, cycles=2, seconds=120):
    if tool not in {r["tool"] for r in catalog()}:
        raise ValueError("tool missing from catalog")
    if len(set(p.resolve() for p in programs.values())) != len(programs):
        raise ValueError("duplicate program path")
    if cycles < 1 or seconds < 1 or not fixture.is_dir():
        raise ValueError("bad fixture or trial count")
    if "puma" in (os.uname().nodename + os.getenv("SLURM_JOB_NODELIST", "")).lower():
        raise ValueError("outside Puma only")
    pristine = snapshot(fixture)
    binaries = {name: digest(p) for name, p in programs.items()}
    if len(set(binaries.values())) != len(binaries):
        raise ValueError("duplicate binary")
    orders = list(itertools.permutations(programs)) * cycles
    random.Random(65).shuffle(orders)
    _, reference = trial(programs["stock"], argv, fixture, pristine, seconds)
    samples = []
    for order in [tuple(programs), *orders]:
        row = {}
        for arm in order:
            elapsed, actual = trial(programs[arm], argv, fixture, pristine, seconds)
            if actual != reference:
                raise ValueError(f"parity failed for {arm}")
            row[arm] = elapsed
        samples.append(row)
    samples = samples[1:]
    if binaries != {name: digest(p) for name, p in programs.items()}:
        raise ValueError("program changed")
    return dict(tool=tool, sha256=binaries, inputs=pristine, outputs=reference,
                samples_ns=samples, exact=True, speedup={
                    k: statistics.median(r["stock"]/r[k] for r in samples) for k in programs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool", required=True)
    p.add_argument("--stock", required=True, type=Path)
    p.add_argument("--blood", required=True, type=Path)
    p.add_argument("--backport", required=True, type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("argv", nargs=argparse.REMAINDER)
    a = p.parse_args()
    programs = {k: getattr(a, k).resolve() for k in ("stock", "blood", "backport")}
    argv = a.argv[1:] if a.argv[:1] == ["--"] else a.argv
    print(json.dumps(run(a.tool, programs, argv, a.fixture, a.cycles, a.timeout)))
