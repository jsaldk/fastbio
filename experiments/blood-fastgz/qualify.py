"""Require matching valid stdout and status. Rejections are a separate gate."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time

from inputs import invalid, stream, valid


def invoke(exe, args, data=None):
    t = time.perf_counter_ns()
    run = subprocess.run([exe, *args], input=data, pipesize=8192 if data is not None else -1, capture_output=True, timeout=30)
    return run, time.perf_counter_ns() - t


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def measure(arms, label, args, expected, data=None):
    def trial(name):
        run, ns = invoke(arms[name], args, data)
        require((run.returncode, run.stdout, run.stderr) == (0, expected, b""),
                (label, name, run.returncode, len(run.stdout), run.stderr[:200]))
        return ns

    for name in arms:
        trial(name)
    orders = list(itertools.permutations(arms)) * (2 if len(arms) == 3 else 1)
    random.Random(901).shuffle(orders)
    times = [{name: trial(name) for name in order} for order in orders]
    print(json.dumps(dict(case=label, digest=hashlib.sha256(expected).hexdigest(),
                          median_ms={k: round(statistics.median(t[k] for t in times)/1e6, 3)
                                     for k in arms},
                          speedup={k: round(statistics.median(t["stock"]/t[k] for t in times), 3)
                                   for k in arms}, ns=times)), flush=True)


def decode(arms, path):
    good = bad = 0
    for packed in valid():
        path.write_bytes(packed)
        raw = gzip.decompress(packed)
        for option in ("-dc", "-t"):
            for name, exe in arms.items():
                p, _ = invoke(exe, [option, "-p", "1", path])
                require((p.returncode, p.stdout, p.stderr) ==
                        (0, raw if option == "-dc" else b"", b""),
                        (good, option, name, p.returncode, len(p.stdout), p.stderr[:200]))
            good += 1
    for packed in invalid():
        path.write_bytes(packed)
        for name, exe in arms.items():
            p, _ = invoke(exe, ["-t", "-p", "1", path])
            require(p.returncode == 1 and not p.stdout, (bad, name, p.returncode, p.stderr[:200]))
        bad += 1
    print(f"decode: {good} exact valid commands, {bad} rejected inputs per arm: {list(arms)}", flush=True)
    if "stock" not in arms:
        return
    n = 8 << 20
    block = random.Random(99).randbytes(8192)
    for label, raw, step, bg in [
        ("single", block * 1024, n, False),
        ("multi", block * 1024, 1 << 20, False),
        ("bgzf", block * 1024, 65280, True),
        ("noise", random.Random(79).randbytes(n), 1 << 20, False),
    ]:
        path.write_bytes(stream(raw, step, bg))
        for mode in ("-dc", "-t"):
            measure(arms, label+mode, [mode, "-p", "1", path], raw if mode == "-dc" else b"")


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as d:
        arms = {"blood": "./native", "blood_libdeflate": "./unpack"}
        if "--full" in sys.argv:
            arms.update(stock="./stock", backport="./port")
        decode(arms, Path(d)/"input.gz")
