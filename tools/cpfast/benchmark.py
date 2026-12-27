#!/usr/bin/env python3
"""Warm-cache copy and move timings. SSH mode requires Python 3 and cpfast on the peer."""

import argparse
import hashlib
import inspect
import os
import random
import re
import secrets
import shlex
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

MIB = 1024 * 1024


def fingerprint(root):
    """Hash names, directory structure, lengths and every byte, including empty files."""
    import hashlib

    digest = hashlib.sha256()

    def visit(path):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        if path.is_symlink():
            raise ValueError(f"unexpected symlink {path}")
        if path.is_dir():
            digest.update(b"d")
            for child in sorted(path.iterdir()):
                visit(child)
        elif path.is_file():
            digest.update(b"f" + path.stat().st_size.to_bytes(8, "big"))
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        else:
            raise ValueError(f"missing or special file {path}")

    visit(root)
    return digest.hexdigest()


def generate(src, tree, count):
    if tree:
        (src / "empty").mkdir(parents=True)
        for i in range(count):
            directory = src / f"group-{i % 32}"
            directory.mkdir(exist_ok=True)
            (directory / f"part-{i}").write_bytes(hashlib.shake_256(str(i).encode()).digest(4096))
    else:
        with src.open("wb") as stream:
            for i in range(count):
                stream.write(hashlib.shake_256(str(i).encode()).digest(MIB))


def remote(host, path, body):
    script = "from pathlib import Path\nimport shutil, sys\np = Path(sys.argv[1])\n" + body
    cmd = ["ssh", "-T", "-oBatchMode=yes", "--", host,
           shlex.join(["python3", "-c", script, str(path)])]
    return subprocess.check_output(cmd, text=True).strip()


@contextmanager
def destination(host, parent):
    if not host:
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            yield Path(tmp).resolve()
        return
    root = parent / ("cpfast-bench-" + secrets.token_hex(16))
    remote(host, root, "p.mkdir(mode=0o700)")
    try:
        yield root
    finally:
        remote(host, root, "shutil.rmtree(p)")


def trial(args, src, expected, tool, j):
    moving = tool in ("mv", "mvfast")
    if fingerprint(src) != expected:
        raise RuntimeError(f"invalid input before {tool}")
    original = src.stat()
    cmd = [str(args.bin_dir / tool), "-j", str(j)] if j else [tool]
    if tool == "scp":
        cmd += ["-B", "-q"]
    if src.is_dir() and not moving:
        cmd += ["-r"]
    with destination(args.host, args.dest_parent) as root:
        dst = root / "result"
        cmd += [str(src), f"{args.host}:{dst}" if args.host else str(dst)]
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = time.perf_counter() - start
        if moving:
            if src.exists() or src.is_symlink():
                raise RuntimeError(f"{tool} left source behind")
        elif fingerprint(src) != expected:
            raise RuntimeError(f"{tool} altered source")
        if args.host:
            actual = remote(args.host, dst, inspect.getsource(fingerprint)
                            + "\nprint(fingerprint(p))")
        else:
            actual = fingerprint(dst)
        if actual != expected:
            raise RuntimeError(f"{tool} destination mismatch")
        renamed = moving and not args.host and os.path.samestat(dst.stat(), original)
        return elapsed, renamed


def benchmark(args, tree, count):
    size = count * 4096 / MIB if tree else count
    name = f"{count} × 4 KiB" if tree else f"{count} MiB file"
    jobs = [("scp", None)] if args.host else [("cp", None), ("mv", None)]
    jobs += [(tool, j) for tool in ("cpfast", "mvfast") for j in args.jobs]
    times = defaultdict(list)
    rng = random.Random(42)
    with tempfile.TemporaryDirectory(dir=args.source_parent) as tmp:
        src = Path(tmp).resolve() / "data"
        generate(src, tree, count)
        expected = fingerprint(src)
        for _ in range(args.repeat):
            order = jobs.copy()
            rng.shuffle(order)
            for tool, j in order:
                if not src.exists():
                    generate(src, tree, count)
                elapsed, renamed = trial(args, src, expected, tool, j)
                times[tool, j, renamed].append(elapsed)
    print(name, flush=True)
    for (tool, j, renamed), samples in sorted(times.items()):
        seconds = statistics.median(samples)
        label = f"{tool} -j {j}" if j else tool
        rate = "rename" if renamed else f"{size / seconds:,.1f} MiB/s"
        print(f"  {label:<14} {seconds:8.4f} s   {rate}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--dest-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--host", help="push to [user@]SSH-alias under --dest-parent")
    parser.add_argument("--bin-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mib", type=int, default=128, help="large file MiB (0 skips)")
    parser.add_argument("--files", type=int, default=1024, help="4 KiB files (0 skips)")
    parser.add_argument("--jobs", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    args.bin_dir = args.bin_dir.resolve()
    if min(args.repeat, *args.jobs) < 1 or min(args.mib, args.files) < 0 or not (args.files or args.mib):
        parser.error("use positive repeats and jobs, and at least one nonzero case")
    if args.host is not None:
        if not re.fullmatch(r"(?:[\w.][\w.-]*@)?[\w.][\w.-]*", args.host, re.ASCII):
            parser.error("use a simple SSH alias, optionally prefixed by user@")
        if not re.fullmatch(r"/[\w./-]*", str(args.dest_parent), re.ASCII):
            parser.error("use an absolute, shell-safe remote destination parent")
    print(f"Median of {args.repeat} runs, warm cache, setup and verification excluded.")
    for tree, count in [(False, args.mib), (True, args.files)]:
        if count:
            benchmark(args, tree, count)


if __name__ == "__main__":
    main()
