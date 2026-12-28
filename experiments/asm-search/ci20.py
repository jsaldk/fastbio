"""Native CI on synthetic data. Keep scientific benchmarks on real cluster inputs."""
import json
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import tempfile

rng = random.Random(261228)
alphabet = b"ACDEFGHIKLMNPQRSTVWY"
lengths = [63, 128, 159, 255, 320, 321, 473, 710]
threads = min(4, len(os.sched_getaffinity(0)))
with tempfile.TemporaryDirectory() as work:
    wd = Path(work)
    def write(path, records):
        with path.open("wb") as stream:
            for i, seq in enumerate(records):
                stream.write(f">{path.name}{i}\n".encode() + seq + b"\n")
    records = [bytes(rng.choices(alphabet, k=n)) for n in lengths * 420]
    write(wd/"targets", records)
    write(wd/"fit", records[:8])
    write(wd/"check", records[8:16])
    for name in ("aa", "ss"):
        out = wd / name
        proc = sp.run([sys.executable, "-B", "tune20.py", name, wd/"fit", wd/"targets",
                       wd/"check", out, "--threads", str(threads)])
        trials = [json.loads(x) for x in (out/"iterations.jsonl").read_text().splitlines()]
        if len(trials) != 20 or not all(x["valid"] for x in trials):
            raise RuntimeError(f"{name} trial failed")
        if proc.returncode and any(x["both_orders"] for x in trials):
            raise RuntimeError(f"{name} confirmation failed")
        best = max(trials, key=lambda x:x["ratio"])
        print("synthetic", name, "exact", len(trials), "best vs mapped", best, flush=True)
