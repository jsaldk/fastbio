"""One fixed-horizon fastgz comparison. Use --self-test for a GNU gzip A/A run."""
import argparse
import gzip
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from properties import EOF, bgzf_block, require, verify


def digest(data):
    return hashlib.sha256(data).hexdigest()


def workload(seed):
    # 16 x 16 KiB members. Vary entropy and make every member distinguishable.
    rng = random.Random(seed)
    return b"".join(rng.randbytes(8192) + rng.randbytes(64) * 128 for _ in range(16))


def fixture(seed, mode):
    if mode == "compress":
        raw = workload(seed)
        return raw, raw
    raw = b"".join(workload(8 * seed + i) for i in range(8))
    blocks = [raw[i:i + 16384] for i in range(0, len(raw), 16384)]
    if mode == "bgzf":
        encoded = b"".join(map(bgzf_block, blocks)) + EOF
    else:
        encoded = b"".join(gzip.compress(b, mtime=0) for b in blocks)
    require(len(encoded) >= 128 * 1024, "fixture misses parallel threshold")
    verify(encoded, raw, mode == "bgzf")
    return encoded, raw


def measure(command, data, raw, filename):
    if filename is not None:
        # File input selects the parallel reader. Refill before each arm.
        filename.write_bytes(data)
        command = [*command, filename]
    start = time.perf_counter_ns()
    run = subprocess.run(command, input=data if filename is None else b"",
                         capture_output=True, timeout=15, check=True)
    elapsed = time.perf_counter_ns() - start
    # Charge process startup and all pipe I/O, exclude the reference decoder.
    if filename is None:
        verify(run.stdout, raw, False)
    else:
        require(run.stdout == raw, "decoded output mismatch")
    return {"ns": elapsed, "bytes": len(run.stdout), "sha256": digest(run.stdout)}


def assess(samples):
    require([s["order"] for s in samples] == ["AB", "BA"] * 6, "incomplete AB/BA set")
    ratios = [s["A"]["ns"] / s["B"]["ns"] for s in samples]
    wins = sum(r > 1.03 for r in ratios)
    # Exact one-sided sign test, assuming independent pairs under the null.
    p = sum(math.comb(12, k) for k in range(wins, 13)) / 4096
    pooled = sum(s["A"]["ns"] for s in samples) / sum(s["B"]["ns"] for s in samples)
    ab, ba = (statistics.median(ratios[i::2]) for i in (0, 1))
    size_ok = all(100 * s["B"]["bytes"] <= 101 * s["A"]["bytes"] for s in samples)
    passed = p < 0.01 and pooled >= 1.05 and min(ab, ba) >= 1.03 and size_ok
    return dict(wins_over_1_03x=wins, sign_p=p, pooled_speedup=pooled,
                median_AB=ab, median_BA=ba, size_ok=size_ok, passes_thresholds=passed)


def check_decision():
    def sample(order, candidate_ns, size=100):
        return {"A": {"ns": 110, "bytes": 100}, "B": {"ns": candidate_ns, "bytes": size},
                "order": order}

    orders = ["AB", "BA"] * 6
    require(assess([sample(o, 100) for o in orders])["passes_thresholds"], "gain missed")
    for negative in ([sample(o, 110) for o in orders],
                     [sample(o, 90 if o == "AB" else 115) for o in orders],
                     [sample(o, 100, 102) for o in orders]):
        require(not assess(negative)["passes_thresholds"], "false promotion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--mode", choices=("compress", "multi", "bgzf"), default="compress")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    if args.self_test:
        if args.baseline or args.candidate or args.mode != "compress":
            parser.error("--self-test is a GNU gzip A/A comparison only")
        paths = dict.fromkeys("AB", Path(shutil.which("gzip") or "/missing/gzip"))
        flags = ["-n", "-c", "-6"]
    elif args.baseline and args.candidate:
        paths = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
        flags = ["-c", "-6", "-p", str(args.threads), "-b", "16K"]
        if args.mode != "compress":
            flags = ["-dc", "-p", str(args.threads)]
    else:
        parser.error("provide both fastgz binaries or --self-test")

    check_decision()
    hashes = {key: digest(path.read_bytes()) for key, path in paths.items()}
    samples = []
    witness = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        filename = None if args.mode == "compress" else Path(tmp) / "fixture.gz"
        for i, order in enumerate(["AB"] + ["AB", "BA"] * 6, start=-1):
            data, raw = fixture(args.seed + i, args.mode)
            sample = dict(order=order, input_sha256=digest(data), input_bytes=len(data))
            for key in order:
                sample[key] = measure([paths[key], *flags], data, raw, filename)
            if i >= 0:  # exclude the warmup
                witness.update(data)
                samples.append(sample)
    for key, path in paths.items():
        require(digest(path.read_bytes()) == hashes[key], f"{key} binary changed")
    result = assess(samples)
    if hashes["A"] == hashes["B"]:
        verdict = "false_positive" if result["passes_thresholds"] else "control"
    else:
        verdict = "supported" if result["passes_thresholds"] else "withheld"
    print(json.dumps(dict(verdict=verdict, mode=args.mode, seed=args.seed, flags=flags, binary_sha256=hashes,
                          workload_sha256=witness.hexdigest(), samples=samples, **result)))
    if verdict == "false_positive":
        return 1
    return 0 if verdict == "supported" or args.self_test else 2


if __name__ == "__main__":
    sys.exit(main())
