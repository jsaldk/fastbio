"""Cold CLI wall times. Check all outputs before reporting any speedup."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]


def benchmark(msa, args, folder):
    digest = None
    samples = {"cpu": [], "cuda": []}
    pairs = None
    for run in range(args.repeats):
        for device in (("cuda", "cpu") if run % 2 else ("cpu", "cuda")):
            out = folder / f"{device}-{run}.res"
            exe = ROOT / f"target/{device}/release/jet2-fast"
            cmd = [str(exe), "--ali", str(msa), "-o", str(out), "--seed", str(args.seed),
                   "-t", str(args.threads), "-n", str(args.iterations), "--verbose"]
            if device == "cuda":
                cmd.append("--cuda-pairs")
            start = perf_counter_ns()
            p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
            samples[device].append((perf_counter_ns() - start) / 1e6)
            if p.returncode:
                raise RuntimeError(f"{device} failed on {msa}\n{p.stderr}")
            mark = re.search(r"jet2-fast: cuda_pairs=([1-9]\d*) trees=", p.stderr)
            if bool(mark) != (device == "cuda"):
                raise RuntimeError(f"unverified {device} backend")
            if mark:
                current = int(mark[1])
                if pairs is not None and current != pairs:
                    raise RuntimeError("CUDA pair count changed")
                pairs = current
            data = out.read_bytes()
            if len(data.splitlines()) < 2:
                raise ValueError(f"{device} returned an empty result")
            got = hashlib.sha256(data).hexdigest()
            if digest is not None and got != digest:
                raise ValueError(f"{msa} output changed on {device} run {run}")
            digest = got
    med = {k: median(v) for k, v in samples.items()}
    speed = med["cpu"] / med["cuda"]
    return dict(msa=str(msa), threads=args.threads, iterations=args.iterations, seed=args.seed,
                cuda_pairs=pairs, res_sha256=digest, samples_ms=samples, median_ms=med,
                speedup=speed, meets_5x=speed >= 5, meets_100x=speed >= 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("msa", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 3 or min(args.threads, args.iterations) < 1:
        parser.error("require >=3 repeats and positive thread / iteration counts")
    passed = True
    for path in args.msa:
        with tempfile.TemporaryDirectory() as tmp:
            result = benchmark(path, args, Path(tmp))
        print(json.dumps(result), flush=True)
        passed &= result["meets_5x"]
    raise SystemExit(0 if passed else 2)
