#!/usr/bin/env python3
"""Compare large gzip decoders on the same files without touching originals."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import shutil
import subprocess
import tempfile
import time


def digest(stream):
    h = hashlib.sha256()
    n = 0
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            return h.hexdigest(), n
        h.update(chunk)
        n += len(chunk)


def children(pid):
    try:
        # Our commands create children from their main thread.
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except (OSError, ValueError):
        return []


def tree_sample(pid):
    todo = children(pid)  # exclude the GNU time wrapper from the workload
    seen = set()
    threads = rss = 0
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        todo.extend(children(p))
        try:
            status = Path(f"/proc/{p}/status").read_text()
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("Threads:"):
                threads += int(line.split()[1])
            elif line.startswith("VmRSS:"):
                rss += int(line.split()[1])
    return threads, rss


def run(cmd, sink, tmp, thread_limit):
    timing = tmp / "time.txt"
    stderr = tmp / "stderr.txt"
    peak_threads = peak_sum_rss = 0
    begin = time.perf_counter()
    with sink.open("wb") as out, stderr.open("wb") as err:
        p = subprocess.Popen(
            ["/usr/bin/time", "-f", "%M %U %S", "-o", str(timing), "--"] + cmd,
            stdout=out, stderr=err,
        )
        while True:
            threads, rss = tree_sample(p.pid)
            peak_threads = max(peak_threads, threads)
            peak_sum_rss = max(peak_sum_rss, rss)
            if p.poll() is not None:
                break
            time.sleep(0.01)
    seconds = time.perf_counter() - begin
    if p.returncode:
        raise RuntimeError(f"decoder failed ({p.returncode}): {stderr.read_text(errors='replace')[-1000:]}")
    if peak_threads > thread_limit:
        raise RuntimeError(f"observed {peak_threads} threads exceeds budget {thread_limit}")
    peak_rss, user, system = map(float, timing.read_text().split())
    return dict(seconds=seconds, max_rss_kib=int(peak_rss), sampled_tree_rss_kib=peak_sum_rss,
                sampled_tree_threads=peak_threads, user_seconds=user, sys_seconds=system)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=lambda s: str(Path(s).resolve()))
    parser.add_argument("--candidate", required=True, type=lambda s: str(Path(s).resolve()))
    parser.add_argument("--rapidgzip", default="rapidgzip")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--input", action="append", required=True, type=Path)
    args = parser.parse_args()
    if not 6 <= args.threads <= 24 or args.reps < 3:
        parser.error("require 6..24 total threads and at least 3 repetitions")
    if len(os.sched_getaffinity(0)) < args.threads:
        parser.error("requested total budget exceeds available affinity")
    direct_rg = shutil.which(args.rapidgzip)
    wrapper_rg = shutil.which('rapidgzip')
    if not direct_rg or not wrapper_rg or Path(direct_rg).resolve() != Path(wrapper_rg).resolve():
        parser.error('rapidgzip must resolve to the same executable on PATH for both routes')
    args.rapidgzip = direct_rg
    if not args.scratch.is_dir():
        parser.error("scratch must be an existing dedicated directory")
    # Positive explicit worker count; reserve control/I/O overhead.
    rp = str((args.threads - 4) // 2)
    pigz_workers = str(max(1, args.threads - 3))
    rows = []
    for dataset_id, source in enumerate(args.input):
        source = source.resolve(strict=True)
        if not source.is_file():
            raise ValueError("input must be a regular file")
        before = source.stat()
        with gzip.open(source, "rb") as decoded:
            expected, raw_bytes = digest(decoded)
        with tempfile.TemporaryDirectory(prefix="fastgz-large-", dir=args.scratch) as root:
            tmp = Path(root)
            output = tmp / "decoded"
            index = tmp / "index"
            native = [args.candidate, "-dc", "-p", str(args.threads)]
            rg = [args.rapidgzip, "-d", "-c", "-f", "--verify", "-P", rp]
            # Create an index from exactly this source; report construction
            # cost separately. Never import an index from outside this run.
            index_receipt = run(rg + ["--export-index", str(index), str(source)],
                                Path(os.devnull), tmp, args.threads)
            if not index.is_file():
                raise RuntimeError("rapidgzip did not produce an index")
            rows.append(dict(dataset=dataset_id, backend="rapidgzip-index-create",
                             sink="null", index_bytes=index.stat().st_size,
                             compressed_bytes=before.st_size, raw_bytes=raw_bytes,
                             **index_receipt))
            commands = [
                ("baseline", [args.baseline, "-dc", "-p", str(args.threads)]),
                ("candidate-native", native),
                ("candidate-large", native + ["--parallel-large"]),
                ("candidate-rapidgzip", native + ["--rapidgzip"]),
                ("pigz", ["pigz", "-dc", "-p", pigz_workers]),
                ("rapidgzip-cold-index", rg),
                ("rapidgzip-reused-index", rg + ["--import-index", str(index)]),
                ("rapidgzip-small-chunks", rg + ["--chunk-size", "1024"]),
            ]
            for sink_kind in ("disk", "null"):
                for trial in range(args.reps):
                    offset = trial % len(commands)
                    order = commands[offset:] + commands[:offset]
                    if trial % 2:
                        order = list(reversed(order))
                    for backend, cmd in order:
                        sink = output if sink_kind == "disk" else Path(os.devnull)
                        # Candidate wrapper locates rapidgzip on PATH; insist
                        # that it resolves to the same executable externally.
                        receipt = run(cmd + [str(source)], sink, tmp, args.threads)
                        parity = None
                        if sink_kind == "disk":
                            with output.open("rb") as decoded:
                                observed = digest(decoded)
                            parity = observed == (expected, raw_bytes)
                            output.unlink()
                            if not parity:
                                raise RuntimeError(f"{backend}: wrong decoded bytes")
                        now = source.stat()
                        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                            now.st_size, now.st_mtime_ns, now.st_ino
                        ):
                            raise RuntimeError("source changed during benchmark")
                        rows.append(dict(dataset=dataset_id, backend=backend, sink=sink_kind,
                                         trial=trial, compressed_bytes=before.st_size,
                                         raw_bytes=raw_bytes, sha256_exact=parity,
                                         mib_per_second=raw_bytes / (1024**2) / receipt["seconds"],
                                         **receipt))
    summary = []
    for key in sorted({(r["dataset"], r["backend"], r["sink"]) for r in rows if "trial" in r}):
        rr = [r for r in rows if (r["dataset"], r["backend"], r["sink"]) == key]
        summary.append(dict(dataset=key[0], backend=key[1], sink=key[2],
                            median_mib_per_second=statistics.median(r["mib_per_second"] for r in rr),
                            max_rss_kib=max(r["max_rss_kib"] for r in rr),
                            max_sampled_tree_rss_kib=max(r["sampled_tree_rss_kib"] for r in rr),
                            max_sampled_tree_threads=max(r["sampled_tree_threads"] for r in rr)))
    print(json.dumps({"thread_budget": args.threads, "rapidgzip_workers": int(rp),
                      "pigz_workers": int(pigz_workers), "rows": rows, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
