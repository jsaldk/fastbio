#!/usr/bin/env python3
"""Replay CPU searches with strict byte parity. Linux, Python 3.9+.

Exit 0 requires all outputs to match both the first and same-round stock
reference. Exit 3 preserves all measurements but rejects the matrix. Bad runs
and bad inputs abort with a nonzero exit and no completed summary.
"""
import argparse
import collections
import copy
import contextlib
import hashlib
import heapq
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

WORKFLOWS = {"easy-search": ["--prefilter-mode", "0"],
             "easy-linsearch": ["--seed-sub-mat", "blosum62.out"]}
REQUIRED = ("stock", "gcc", "clang", "rust55")
CANDIDATE_ENV = {"FASTBIO_LINSEARCH_STOCK": "1"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def same_bytes(a, b):
    with a.open("rb") as f, b.open("rb") as g:
        while True:
            block = f.read(1024 * 1024)
            if block != g.read(1024 * 1024):
                return False
            if not block:
                return True


def sorted_rows(path, dest, chunk_size=65536):
    """External sort after timing. Preserve every field and duplicate verbatim."""
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, path.open("rb") as src:
        chunks = []
        count = 0
        while True:
            lines = list(itertools.islice(src, chunk_size))
            if not lines:
                break
            for i, line in enumerate(lines):
                line = line.removesuffix(b"\n").removesuffix(b"\r")
                cells = line.split(b"\t")
                if len(cells) != 12 or not all(cells) or not all(
                        math.isfinite(float(x)) for x in cells[2:]):
                    raise ValueError(f"{path}:{count+i+1}: invalid m8 row")
                lines[i] = line + b"\n"
            count += len(lines)
            chunk = Path(tmp) / str(len(chunks))
            chunks.append(chunk)
            with chunk.open("wb") as out:
                out.writelines(sorted(lines))
        with contextlib.ExitStack() as stack, dest.open("wb") as out:
            streams = [stack.enter_context(x.open("rb")) for x in chunks]
            out.writelines(heapq.merge(*streams))
    return count


def groups(stream):
    # The trailing delimiter keeps prefix IDs in the same order as full rows.
    def key(row):
        return row[:row.index(b"\t", row.index(b"\t") + 1) + 1]
    for pair, rows in itertools.groupby(stream, key):
        yield pair, collections.Counter(rows)


def difference(ref, cur):
    """Compare two sorted tables, holding one query-target group per side."""
    matched = changed = missing = extra = 0
    with ref.open("rb") as a, cur.open("rb") as b:
        left, right = groups(a), groups(b)
        x, y = next(left, None), next(right, None)
        while x or y:
            if not y or (x and x[0] < y[0]):
                missing += sum(x[1].values())
                x = next(left, None)
            elif not x or y[0] < x[0]:
                extra += sum(y[1].values())
                y = next(right, None)
            else:
                n, m = sum(x[1].values()), sum(y[1].values())
                exact = sum((x[1] & y[1]).values())
                matched += exact
                changed += min(n, m) - exact
                missing += max(0, n - m)
                extra += max(0, m - n)
                x, y = next(left, None), next(right, None)
    return dict(matched_rows=matched, changed_rows=changed,
                missing_pairs=missing, extra_pairs=extra)


def parity(ref, cur):
    exact = (ref["sha256"] == cur["sha256"]
             and same_bytes(Path(ref["file"]), Path(cur["file"])))
    if ref["sorted_sha256"] == cur["sorted_sha256"]:
        counts = dict(matched_rows=ref["rows"], changed_rows=0, missing_pairs=0, extra_pairs=0)
    else:
        counts = difference(ref["sorted"], cur["sorted"])
    return dict(identical_bytes=exact, identical_rows=counts["matched_rows"] == ref["rows"] == cur["rows"],
                **counts)


def orders(names, rounds):
    """One warm-up, then rotate the first arm and mirror successive pairs."""
    yield names
    for i in range(rounds):
        start = (i // 2) % len(names)
        order = names[start:] + names[:start]
        yield order[::-1] if i % 2 else order


def invoke(args, workflow, name, exe, index, env):
    directory = args.out / workflow / str(index) / name
    directory.mkdir(parents=True)
    env = {**env, **(CANDIDATE_ENV if name == "candidate" else {})}
    log = directory / "run.log"
    path = directory / "hits.m8"
    with tempfile.TemporaryDirectory(dir=directory) as tmp, log.open("wb") as f:
        cmd = [str(exe), workflow, str(args.queries), str(args.target), path.name,
               Path(tmp).name, "--threads", str(args.threads), *WORKFLOWS[workflow]]
        start = time.perf_counter_ns()
        with subprocess.Popen(cmd, cwd=directory, env=env, stdout=f, stderr=subprocess.STDOUT) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            elapsed = (time.perf_counter_ns() - start) / 1e9
            proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}, see {log}")
        if path.is_symlink() or not path.is_file() or (name == "stock" and not path.stat().st_size):
            raise ValueError(f"Missing output or empty reference at {path}, see {log}")
    return dict(workflow=workflow, arm=name, round=index, command=cmd, file=str(path),
                wall_s=elapsed, user_s=usage.ru_utime, sys_s=usage.ru_stime,
                peak_process_kib=usage.ru_maxrss)


def summarize(rounds, name):
    runs = [r[name] for r in rounds]
    timings = [r[name]["wall_s"] for r in rounds[1:]]
    paired = [r["stock"]["wall_s"] / r[name]["wall_s"] for r in rounds[1:]]
    passed = all(run[k]["identical_bytes"] for run in runs for k in ("fixed", "paired"))
    return dict(exact=passed,
                serial_byte_failures=([r["round"] for r in runs if not r["serial_bytes"]]
                                      if "serial_bytes" in runs[0] else None),
                median_wall_s=statistics.median(timings),
                median_paired_speedup=statistics.median(paired),
                qualified_speedup=statistics.median(paired) if passed else None,
                wins=sum(x > 1 for x in paired),
                max_process_kib=max(r["peak_process_kib"] for r in runs[1:]),
                distinct_raw_hashes=len({r["sha256"] for r in runs}),
                distinct_sorted_hashes=len({r["sorted_sha256"] for r in runs}),
                fixed_byte_failures=[r["round"] for r in runs if not r["fixed"]["identical_bytes"]],
                paired_byte_failures=[r["round"] for r in runs if not r["paired"]["identical_bytes"]],
                fixed_row_failures=[r["round"] for r in runs if not r["fixed"]["identical_rows"]],
                paired_row_failures=[r["round"] for r in runs if not r["paired"]["identical_rows"]])


def replay(args, workflow, arms, env, stream):
    rounds = []
    serial = None
    if args.serial_check:
        single = copy.copy(args)
        single.threads = 1
        serial = invoke(single, workflow, "stock", arms["stock"], -1,
                        dict(env, OMP_NUM_THREADS="1"))
        serial["sha256"] = digest(Path(serial["file"]))
        (args.out / workflow / "serial.json").write_text(json.dumps(serial, indent=2) + "\n")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        for index, order in enumerate(orders(list(arms), args.rounds)):
            print(workflow, index, *order, flush=True)
            current = {name: invoke(args, workflow, name, arms[name], index, env) for name in order}
            rounds.append(current)
            for name, run in current.items():
                path = Path(run["file"])
                sorted_path = Path(tmp) / f"{index}-{name}"
                run.update(sha256=digest(path), rows=sorted_rows(path, sorted_path),
                           sorted=sorted_path, sorted_sha256=digest(sorted_path))
            for run in current.values():
                if serial:
                    run["serial_bytes"] = same_bytes(Path(serial["file"]), Path(run["file"]))
                run["fixed"] = parity(rounds[0]["stock"], run)
                run["paired"] = parity(current["stock"], run)
                print(json.dumps({k: v for k, v in run.items() if k != "sorted"}), file=stream, flush=True)
            for name, run in current.items():
                if index or name != "stock":
                    run["sorted"].unlink()
    return {name: summarize(rounds, name) for name in arms}


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for name in (*REQUIRED, "candidate", "queries", "target", "out"):
        p.add_argument("--" + name, type=Path, required=name != "candidate")
    p.add_argument("--serial-check", action="store_true",
                   help="Also compare every file to a separate one-thread stock run")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--workflow", choices=("both", *WORKFLOWS), default="both")
    p.add_argument("--extra", action="append", default=[], metavar="NAME=FILE")
    args = p.parse_args(argv)
    if min(args.threads, args.rounds) < 1:
        p.error("threads and rounds must be positive")
    arms = {k: getattr(args, k) for k in (*REQUIRED, "candidate") if getattr(args, k)}
    for extra in args.extra:
        name, _, path = extra.partition("=")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or not path or name in (*arms, "candidate"):
            p.error(f"Invalid or duplicate extra arm {extra!r}")
        arms[name] = Path(path)
    args.out = args.out.resolve()
    args.queries = args.queries.resolve(strict=True)
    args.target = args.target.resolve(strict=True)
    return args, {k: v.resolve(strict=True) for k, v in arms.items()}


def main(argv=None):
    args, arms = parse(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    files = [args.queries, args.target, *arms.values()]
    if any(not f.is_file() or not f.stat().st_size for f in files):
        raise ValueError("Provide nonempty FASTA and executable files")
    hashes = {str(f): digest(f) for f in files}
    env = {k: v for k, v in os.environ.items() if k != "RUNNER" and not k.startswith(("MMSEQS_", "FASTBIO_"))}
    settings = dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(args.threads),
                    OMP_DYNAMIC="FALSE", LC_ALL="C")
    env.update(settings)
    config = dict(host=platform.node(), cpus=sorted(os.sched_getaffinity(0)),
                  slurm_job_id=env.get("SLURM_JOB_ID"), sge_job_id=env.get("JOB_ID"),
                  serial_check=args.serial_check, queries=str(args.queries),
                  target=str(args.target), threads=args.threads, rounds=args.rounds,
                  workflow=args.workflow, arms={k: str(v) for k, v in arms.items()},
                  sha256=hashes, settings=settings, candidate_only=CANDIDATE_ENV)
    (args.out / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    with (args.out / "results.jsonl").open("x") as stream:
        results = {w: replay(args, w, arms, env, stream)
                   for w in WORKFLOWS if args.workflow in (w, "both")}
    if any(digest(f) != hashes[str(f)] for f in files):
        raise ValueError("An input or executable changed during the benchmark")
    exact = all(s["exact"] for arms_summary in results.values() for s in arms_summary.values())
    summary = json.dumps(dict(exact=exact, workflows=results), indent=2) + "\n"
    (args.out / "summary.json").write_text(summary)
    print(summary)
    return 0 if exact else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
