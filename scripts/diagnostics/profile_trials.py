"""Parity-gated paired trials for local executable variants on Linux."""
import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time


EVENTS = ("cycles", "instructions", "cache-misses")


class TrialError(Exception):
    pass


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def reap_orphans():
    """Make this Linux runner responsible for unjoined workers, even in a container."""
    set_subreaper, get_subreaper = 36, 37  # linux/prctl.h
    libc = ctypes.CDLL(None, use_errno=True)

    def prctl(option, arg):
        if libc.prctl(option, arg, 0, 0, 0) < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))

    previous = ctypes.c_int()
    prctl(get_subreaper, ctypes.byref(previous))
    if not previous.value:
        prctl(set_subreaper, 1)
    try:
        yield
    finally:
        if not previous.value:
            prctl(set_subreaper, 0)


def stop_workers(group):
    """Called after the leader was reaped. Only its workers can still be in this group."""
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        return False
    # Descendants are adopted as their parents exit. Reap only this trial's group.
    while True:
        try:
            os.waitpid(-group, 0)
        except ChildProcessError:
            break
    return True


@reap_orphans()
def measure(command, cwd, stdout, limit):
    """Collect wall time and CPU accounting for one invocation."""
    expired = threading.Event()

    def cancel():
        expired.set()
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    start = time.perf_counter_ns()
    proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=stdout, stderr=subprocess.DEVNULL, start_new_session=True)
    timer = threading.Timer(limit, cancel)
    try:
        timer.start()
        _, status, usage = os.wait4(proc.pid, 0)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        proc.returncode = os.waitstatus_to_exitcode(status)
    finally:
        timer.cancel()
        if timer.ident is not None:
            timer.join()
        if proc.returncode is None:
            cancel()
            proc.wait()
        survivors = stop_workers(proc.pid)
    if expired.is_set() or elapsed > 1000 * limit:
        raise TrialError("timeout")
    if proc.returncode:
        suffix = " with unjoined workers" if survivors else ""
        raise TrialError(f"exit {proc.returncode}{suffix}")
    if survivors:
        raise TrialError("unjoined workers")
    user, system = usage.ru_utime * 1000, usage.ru_stime * 1000
    return dict(ms=elapsed, kib=usage.ru_maxrss, user_ms=user, system_ms=system,
                effective_cores=(user + system) / elapsed)


def read_counters(path):
    counts = {}
    for line in path.read_text().splitlines():
        fields = line.split(";")
        if len(fields) >= 3 and fields[2] in EVENTS and fields[0].strip().isdigit():
            counts[fields[2]] = int(fields[0])
    return counts


def run(exe, args, deadline, perf=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        work = root / "work"
        work.mkdir()
        stats = root / "counters"
        command = [exe, *args.argv]
        if perf:
            command = [perf, "stat", "-x", ";", "-e", ",".join(EVENTS),
                       "-o", stats, "--", *command]
        stdout = root / "stdout"
        with stdout.open("wb") as stream:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TrialError("budget exhausted")
            metrics = measure(command, work, stream, min(args.timeout, remaining))
        outputs = [work / p for p in args.file] or [stdout]
        hashes = []
        for output in outputs:
            if output.is_symlink() or not output.is_file() or output.resolve() != output:
                raise TrialError("missing or linked output")
            if not args.allow_empty and not output.stat().st_size:
                raise TrialError("empty output")
            hashes.append(digest(output))
        return hashes, metrics, read_counters(stats) if perf else {}


def summarize(pairs, threshold):
    ratios = [p["base_ms"] / p["variant_ms"] for p in pairs]
    speed = statistics.median(ratios)
    wins = sum(r > 1 for r in ratios)
    passes = (speed >= threshold and wins >= math.ceil(.75 * len(pairs))
              and all(statistics.median(ratios[i::2]) > 1 for i in (0, 1)))
    row = {"speedup": round(speed, 5), "wins": wins}
    for prefix in ("base", "variant"):
        for field in ("_ms", "_user_ms", "_system_ms"):
            key = prefix + field
            row[key] = round(statistics.median(p[key] for p in pairs), 3)
        cpu = sum(p[prefix + "_user_ms"] + p[prefix + "_system_ms"] for p in pairs)
        wall = sum(p[prefix + "_ms"] for p in pairs)
        row[prefix + "_effective_cores"] = round(cpu / wall, 4)
        row[prefix + "_peak_kib"] = max(p[prefix + "_kib"] for p in pairs)
    row["status"] = "eligible" if passes else "no win"
    return row


def profile_delta(row):
    """Prioritize one follow-up measurement. Counters do not establish cause."""
    for side in ("base", "variant"):
        cycles = row.get(side + "_cycles")
        ins = row.get(side + "_instructions")
        misses = row.get(side + "_cache-misses")
        if cycles and ins:
            row[side + "_ipc"] = round(ins / cycles, 4)
        if ins and misses is not None:
            row[side + "_mpki"] = round(1000 * misses / ins, 4)
    if row["status"] == "eligible":
        row["follow_up"] = "validate on a held-out workload"
        return
    for metric, action in [("instructions", "compare hot symbols by instruction count"),
                           ("mpki", "sample cache misses by symbol"),
                           ("peak_kib", "compare allocation profiles")]:
        before, after = row.get("base_" + metric), row.get("variant_" + metric)
        if before is not None and after is not None and after > before * 1.1:
            row["follow_up"] = action
            return
    row["follow_up"] = "inspect time samples and variation between pairs"


def compare(args):
    deadline = time.monotonic() + args.budget
    perf = shutil.which("perf") if args.perf else None
    if perf:
        # Many clusters install perf while disallowing hardware counters.
        try:
            with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "wb") as stream:
                measure([perf, "stat", "-e", ",".join(EVENTS), "--", "/bin/true"],
                        tmp, stream, min(5, args.budget, args.timeout))
        except (TrialError, OSError):
            perf = None
    summary = {"winner": None, "pairs_requested": args.pairs, "min_speedup": args.min_speedup,
               "base_bytes": args.baseline.stat().st_size}
    result = {"kind": "profile", "tool": args.tool, "summary": summary, "rows": [],
              "samples": {}, "base_sha256": digest(args.baseline), "variants": {},
              "argv": args.argv, "files": args.file}
    try:
        result["inherited_affinity"] = sorted(os.sched_getaffinity(0))
        summary["affinity_cpus"] = len(result["inherited_affinity"])
    except (AttributeError, OSError):
        summary["affinity_cpus"] = None
    expected = None
    base_failed = False
    for name, variant in args.candidate:
        pairs = result["samples"][name] = []
        row = {"variant": name, "status": "incomplete", "pairs": 0}
        result["rows"].append(row)
        if base_failed:
            row["status"] = "invalid baseline"
            continue
        side = "variant"
        try:
            row["bytes"] = variant.stat().st_size
            result["variants"][name] = digest(variant)
            engines = {"base": args.baseline, "variant": variant}
            # Establish the oracle from the reference, including when warmups=0.
            for i in range(-args.warmups, args.pairs):
                sample = {"order": "BA" if i > 0 and i % 2 else "AB"}
                for side in (reversed(engines) if sample["order"] == "BA" else engines):
                    hashes, metrics, _ = run(engines[side], args, deadline)
                    if expected is None:
                        expected = result["output_sha256"] = hashes
                    if hashes != expected:
                        raise TrialError("parity mismatch")
                    sample.update({side + "_" + key: value for key, value in metrics.items()})
                if i >= 0:
                    pairs.append(sample)
                    row["pairs"] = len(pairs)
            if args.perf:
                row["perf"] = "unavailable"
            if perf:
                for side, exe in engines.items():
                    hashes, _, counters = run(exe, args, deadline, perf)
                    if hashes != expected:
                        raise TrialError("perf parity mismatch")
                    for event, count in counters.items():
                        row[side + "_" + event] = count
                row["perf"] = ("complete" if all(f"{s}_{e}" in row for s in engines for e in EVENTS)
                               else "incomplete")
            row.update(summarize(pairs, args.min_speedup))
            profile_delta(row)
        except (TrialError, OSError) as exc:
            row["status"] = f"{side} {exc}"
            base_failed = side == "base"
    eligible = [r for r in result["rows"] if r["status"] == "eligible"]
    if base_failed:
        summary["invalid_baseline"] = True
        for row in eligible:
            row["status"] = "invalid baseline"
            row.pop("follow_up", None)
    elif eligible:
        summary["winner"] = max(eligible, key=lambda r: r["speedup"])["variant"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--budget", type=float, default=1800)
    parser.add_argument("--min-speedup", type=float, default=1.05)
    parser.add_argument("--file", action="append", default=[], metavar="RELATIVE_OUTPUT")
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.argv[:1] == ["--"]:
        args.argv = args.argv[1:]
    if args.pairs < 4 or args.pairs % 2 or args.warmups < 0:
        parser.error("use an even number of pairs >= 4 and nonnegative warmups")
    limits = (args.budget, args.timeout, args.min_speedup)
    if not all(math.isfinite(x) and x > 0 for x in limits) or args.min_speedup <= 1:
        parser.error("positive finite budgets and min-speedup > 1 required")
    if any(not p or Path(p).is_absolute() or ".." in Path(p).parts for p in args.file):
        parser.error("outputs must be relative to the trial directory")
    args.baseline = args.baseline.absolute()
    variants = {}
    for spec in args.candidate:
        name, _, path = spec.partition("=")
        if not name or not path or name in variants:
            parser.error("each candidate requires a unique NAME=PATH")
        variants[name] = Path(path).absolute()
    args.candidate = variants.items()
    for path in [args.baseline, *variants.values()]:
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"not an executable file: {path}")
    if args.out.exists():
        parser.error("choose a new report path")
    try:
        result = compare(args)
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except OSError as exc:
        parser.error(str(exc))
    return int(any(row["status"] not in ("eligible", "no win") for row in result["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
