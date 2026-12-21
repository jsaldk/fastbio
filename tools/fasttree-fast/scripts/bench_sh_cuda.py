"""Check unrounded SH support and time identical whole FastTree inference runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

MODES = {
    "cpu": ("cpu", "0"),
    "cuda_seed": ("cuda", "0"),
    "cuda_sh": ("cuda", "1"),
    "check": ("cuda", "check"),
}


def run(args, mode):
    device, sh = MODES[mode]
    cmd = [str(args.binary.resolve()), "--device", device, "-threads", str(args.threads),
           "-seed", "2026", "-boot", str(args.boot)]
    if args.nt:
        cmd.append("-nt")
    cmd.append(str(args.alignment.resolve()))
    env = dict(os.environ, FASTTREE_CUDA_SH=sh, FASTTREE_GPU_STATS="1", FT_REFERENCE="0")
    start = time.perf_counter()
    result = subprocess.run(cmd, env=env, capture_output=True)
    elapsed = time.perf_counter() - start
    stderr = result.stderr.decode(errors="replace")
    if result.returncode or not result.stdout.strip().endswith(b";"):
        raise RuntimeError(f"{mode} did not complete inference\n{stderr[-2400:]}")
    records = re.findall(r"CUDA SH nodes=(\d+) boot=(\d+) check=(true|false)", stderr)
    if sh == "0":
        if records:
            raise RuntimeError(f"{mode} unexpectedly offloaded SH")
        nodes = 0
    else:
        nodes = sum(int(n) for n, b, check in records
                    if int(b) == args.boot and check == str(mode == "check").lower())
        if not nodes:
            raise RuntimeError(f"{mode} did not exercise SH on CUDA\n{stderr[-2400:]}")
    # A CUDA context can initialise without the alignment taking the seed path.
    # Count rows actually consumed, excluding speculative work.
    scans = re.findall(r"gpu seed scan: \d+ batches, \d+ seed rows computed, (\d+) used,", stderr)
    if device == "cpu" and scans:
        raise RuntimeError("CPU baseline unexpectedly offloaded the seed scan")
    return elapsed, hashlib.sha256(result.stdout).hexdigest(), nodes, sum(map(int, scans))


def benchmark(args):
    # Warm every path and verify the unrounded CPU/GPU comparison first.
    _, digest, expected, seed_rows = run(args, "check")
    trials = {key: [] for key in ("cpu", "cuda_seed", "cuda_sh")}
    for iteration in range(-1, args.repeat):
        for key in (reversed(trials) if iteration % 2 else trials):
            seconds, tree, nodes, used = run(args, key)
            if tree != digest or (key == "cuda_sh" and nodes != expected):
                raise RuntimeError(f"parity failure in {key}, iteration {iteration}")
            if key != "cpu" and used != seed_rows:
                raise RuntimeError(f"seed coverage changed in {key}, iteration {iteration}")
            if iteration >= 0:
                trials[key].append(seconds)
    medians = {k: statistics.median(v) for k, v in trials.items()}
    return dict(alignment=str(args.alignment), threads_requested=args.threads, boot=args.boot,
                checked_nodes=expected, cuda_seed_rows_used=seed_rows,
                tree_sha256=digest, seconds=trials, median_s=medians,
                speedup_vs_cpu=medians["cpu"] / medians["cuda_sh"],
                speedup_vs_existing_cuda_mode=medians["cuda_seed"] / medians["cuda_sh"],
                speedup_vs_seed_only=medians["cuda_seed"] / medians["cuda_sh"] if seed_rows else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("alignment", type=Path)
    parser.add_argument("--nt", action="store_true")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=5)
    options = parser.parse_args()
    if min(options.threads, options.boot, options.repeat) <= 0:
        parser.error("threads, boot and repeat must all be positive")
    print(json.dumps(benchmark(options), indent=2))
