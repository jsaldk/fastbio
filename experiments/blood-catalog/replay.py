"""Measure exact command parity for trusted local executables and fixtures."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import selectors
import signal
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


def timed(command, wd, stdout, stderr, seconds):
    """Measure a direct Linux child. Keep digesting and staging outside timing."""
    with selectors.DefaultSelector() as selector:
        start = time.perf_counter_ns()
        with subprocess.Popen(command, cwd=wd, stdin=subprocess.DEVNULL,
                              stdout=stdout, stderr=stderr, start_new_session=True) as child:
            try:
                fd = os.pidfd_open(child.pid)
                try:
                    selector.register(fd, selectors.EVENT_READ)
                    if not selector.select(seconds):
                        raise subprocess.TimeoutExpired(command, seconds)
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                    elapsed = time.perf_counter_ns() - start
                finally:
                    os.close(fd)
            finally:
                if child.returncode is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        if child.returncode:
            raise RuntimeError(f"{command[0].name} failed with code {child.returncode}")
        return elapsed, usage.ru_maxrss


def trial(binary, args, data, pristine, seconds):
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d) / "case"
        shutil.copytree(data, wd, symlinks=True)
        if snapshot(wd) != pristine:
            raise RuntimeError("unstable input")
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            elapsed, peak = timed([binary, *args], wd, stdout, stderr, seconds)
            stdout.seek(0)
            stderr.seek(0)
            outputs = [hashlib.file_digest(f, "sha256").hexdigest() for f in (stdout, stderr)]
        return elapsed, peak, dict(code=0, streams=outputs, files=snapshot(wd))


def repetitions(arms):
    return 24 if set(arms) == {"stock", "asm"} else 2


def run(tool, programs, argv, fixture, cycles=None, seconds=120, *, pins=None, corpus=None):
    if tool not in {r["tool"] for r in catalog()}:
        raise ValueError("tool missing from catalog")
    arms = {"stock", "blood", "backport"}
    if set(programs) not in ({"stock", "asm"}, arms, arms | {"asm"}):
        raise ValueError("expected stock and ASM, or a complete legacy comparison")
    if cycles is None:
        cycles = repetitions(programs)
    if len(set(p.resolve() for p in programs.values())) != len(programs):
        raise ValueError("duplicate program path")
    if cycles < 1 or seconds < 1 or not fixture.is_dir():
        raise ValueError("bad fixture or trial count")
    if "puma" in (os.uname().nodename + os.getenv("SLURM_JOB_NODELIST", "")).lower():
        raise ValueError("outside Puma only")
    pristine = snapshot(fixture)
    binaries = {name: digest(p) for name, p in programs.items()}
    if pins is not None and binaries != pins:
        raise ValueError("program pin mismatch")
    if corpus is not None and {k: v[1] for k, v in pristine.items() if v[1]} != corpus:
        raise ValueError("input pin mismatch")
    if len(set(binaries.values())) != len(binaries):
        raise ValueError("duplicate binary")
    orders = list(itertools.permutations(programs)) * cycles
    random.Random(65).shuffle(orders)
    _, _, reference = trial(programs["stock"], argv, fixture, pristine, seconds)
    samples, memory = [], []
    for order in [tuple(programs), *orders]:
        row, rss = {}, {}
        for arm in order:
            elapsed, rss[arm], actual = trial(programs[arm], argv, fixture, pristine, seconds)
            if actual != reference:
                if actual["streams"] != reference["streams"]:
                    where = "stdout" if actual["streams"][0] != reference["streams"][0] else "stderr"
                else:
                    where = next(p for p in sorted(actual["files"].keys() | reference["files"].keys())
                                 if actual["files"].get(p) != reference["files"].get(p))
                raise ValueError(f"parity failed for {arm} on {where}")
            row[arm] = elapsed
        samples.append(row)
        memory.append(rss)
    samples = samples[1:]
    if snapshot(fixture) != pristine:
        raise ValueError("fixture changed")
    if binaries != {name: digest(p) for name, p in programs.items()}:
        raise ValueError("program changed")
    return dict(tool=tool, sha256=binaries, inputs=pristine, outputs=reference,
                samples_ns=samples, exact=True,
                median_ms={k: statistics.median(r[k] for r in samples)/1e6 for k in programs},
                max_rss_kib={k: max(r[k] for r in memory[1:]) for k in programs},
                speedup={
                    k: statistics.median(r["stock"]/r[k] for r in samples) for k in programs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool", required=True)
    p.add_argument("--stock", required=True, type=Path)
    p.add_argument("--blood", type=Path)
    p.add_argument("--backport", type=Path)
    p.add_argument("--asm", type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--cycles", type=int)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("argv", nargs=argparse.REMAINDER)
    a = p.parse_args()
    programs = {k: getattr(a, k).resolve() for k in ("stock", "asm", "blood", "backport")
                if getattr(a, k) is not None}
    argv = a.argv[1:] if a.argv[:1] == ["--"] else a.argv
    print(json.dumps(run(a.tool, programs, argv, a.fixture, a.cycles, a.timeout)))
