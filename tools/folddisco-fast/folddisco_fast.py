#!/usr/bin/env python3
"""Offline FoldDisco batch adapter. Requires a local FoldDisco executable."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple


class Request(NamedTuple):
    source: str
    query: str
    name: str


def read_requests(path):
    rows = []
    names = set()
    sources = set()
    with path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3 or not all(fields) or "\0" in line:
                raise ValueError(f"{path}:{i}: expected three nonempty TSV fields")
            row = Request(*fields)
            if row.name in (".", "..") or Path(row.name).name != row.name or "\\" in row.name:
                raise ValueError(f"{path}:{i}: expected an output basename")
            if row.name in names:
                raise ValueError(f"{path}:{i}: repeated output name {row.name!r}")
            if row.query.endswith((".tsv", ".txt")) or row.query.startswith("-"):
                raise ValueError(f"{path}:{i}: expected a literal query")
            if row.source.startswith("-") or (row.source not in sources and not Path(row.source).is_file()):
                raise ValueError(f"{path}:{i}: missing or invalid input file")
            sources.add(row.source)
            names.add(row.name)
            rows.append(row)
    if not rows:
        raise ValueError("empty request manifest")
    return rows


def worker_count(requested):
    if requested < 0:
        raise ValueError("--threads must be nonnegative")
    # Reserve one slot each for this launcher and the stock process's main thread.
    limits = [24, os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    slurm = os.getenv("SLURM_CPUS_PER_TASK", "")
    if slurm.isdecimal() and int(slurm):
        limits.append(int(slurm))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        value, period = quota.read_text().split()
        if value != "max" and int(period) > 0:
            limits.append(max(1, int(value) // int(period)))
    if requested:
        limits.append(requested)
    return max(1, min(limits) - 2)


def execute(rows, command, folder, mode, batch_size=0, timeout=None):
    """Run one arm. Return the number of submitted rows and stock launches."""
    folder.mkdir()
    launches = 0

    def launch(args):
        nonlocal launches
        subprocess.run(command + args, check=True, stdout=subprocess.DEVNULL, timeout=timeout)
        launches += 1

    if mode == "single":
        for row in rows:
            launch(["-p", row.source, "-q", row.query, "-o", str(folder / row.name)])
        return len(rows), launches

    # Deduplicate globally before splitting. A repeated request in a later
    # chunk must not be sent to the stock executable again.
    selected = rows
    copies = []
    if mode == "coalesced":
        first = {}
        for row in rows:
            key = row.source, row.query
            if key in first:
                copies.append((first[key].name, row.name))
            else:
                first[key] = row
        selected = list(first.values())
    manifest = folder.parent / "requests.tsv"
    if any(c in str(folder) for c in "\t\r\n"):
        raise ValueError("batch scratch path cannot contain tabs or newlines")
    size = batch_size or len(selected)
    for start in range(0, len(selected), size):
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            for i in range(start, min(start + size, len(selected))):
                row = selected[i]
                stream.write(f"{row.source}\t{row.query}\t{folder / row.name}\n")
        launch(["-q", str(manifest)])
    for original, duplicate in copies:
        source = folder / original
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"missing regular output {original}")
        # A stray native output must never be overwritten by a duplicate.
        with source.open("rb") as src, (folder / duplicate).open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    return len(selected), launches


def require_new_directory(dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("output directory must be new")


def validate(rows, folder, digest=False):
    if {p.name for p in folder.iterdir()} != {r.name for r in rows}:
        raise ValueError("unexpected or missing output files")
    hashes = {}
    for row in rows:
        path = folder / row.name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"not a regular output: {row.name}")
        if digest:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            hashes[row.name] = h.digest()
    return hashes


def benchmark(rows, command, rounds, scratch, batch_size=0, timeout=None):
    modes = ["single", "native", "coalesced"]
    times = {key: [] for key in modes}
    launches = {}
    submitted = {}
    reference = None
    for i in range(rounds):
        start = i % len(modes)
        for mode in modes[start:] + modes[:start]:
            with tempfile.TemporaryDirectory(dir=scratch) as root:
                folder = Path(root).absolute() / "outputs"
                t0 = time.perf_counter()
                submitted[mode], launches[mode] = execute(
                    rows, command, folder, mode, batch_size, timeout)
                times[mode].append(time.perf_counter() - t0)
                actual = validate(rows, folder, digest=True)
                if reference is None:
                    reference = actual
                elif actual != reference:
                    bad = next(key for key in reference if actual[key] != reference[key])
                    raise ValueError(f"{mode} round {i + 1}: byte parity failed for {bad}")
    return {"seconds": times, "median_seconds": {k: statistics.median(v) for k, v in times.items()},
            "matched_files": len(rows), "launches_per_round": launches,
            "submitted_per_round": submitted}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", default="folddisco")
    parser.add_argument("--index", required=True, help="existing local index prefix")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=0, help="CPU budget (0 = auto, ceiling 24)")
    parser.add_argument("--batch-size", type=int, default=0, metavar="N",
                        help="rows per stock batch after grouping (0 = all)")
    parser.add_argument("--timeout", type=float, metavar="SECONDS",
                        help="positive time limit for each stock process")
    parser.add_argument("--header", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out-dir", type=Path, help="new directory for coalesced results")
    action.add_argument("--benchmark", type=int, metavar="ROUNDS")
    parser.add_argument("--scratch", type=Path, help="existing benchmark scratch directory")
    args = parser.parse_args()
    try:
        binary = shutil.which(args.binary)
        if not binary:
            raise ValueError("FoldDisco executable unavailable")
        if not args.index or args.index.startswith("-"):
            raise ValueError("invalid index prefix")
        if args.batch_size < 0:
            raise ValueError("--batch-size must be nonnegative")
        if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
            raise ValueError("--timeout must be positive and finite")
        workers = worker_count(args.threads)
        command = [binary, "query", "-i", args.index, "-t", str(workers)]
        if args.header:
            command.append("--header")
        rows = read_requests(args.manifest)
        summary = {"requests": len(rows), "unique": len({r[:2] for r in rows}),
                   "workers": workers, "binary": binary, "batch_size": args.batch_size,
                   "timeout": args.timeout}
        if args.benchmark is not None:
            if args.benchmark < 1:
                raise ValueError("--benchmark requires at least one round")
            summary.update(benchmark(rows, command, args.benchmark, args.scratch,
                                     args.batch_size, args.timeout))
        else:
            if args.scratch is not None:
                raise ValueError("--scratch applies only to --benchmark")
            dest = args.out_dir.absolute()
            require_new_directory(dest)
            with tempfile.TemporaryDirectory(dir=dest.parent) as root:
                folder = Path(root).absolute() / "outputs"
                summary["submitted"], summary["launches"] = execute(
                    rows, command, folder, "coalesced", args.batch_size, args.timeout)
                validate(rows, folder)
                require_new_directory(dest)
                folder.rename(dest)
        print(json.dumps(summary, sort_keys=True))
    except subprocess.TimeoutExpired as error:
        print(f"folddisco-fast: stock process timed out after {error.timeout}s", file=sys.stderr)
        return 1
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"folddisco-fast: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
