"""Balanced comparisons of the three regular-file implementations, no remote access."""
import argparse
from itertools import permutations
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

from compare import BIN, MIB, digest


def measure(src, dst, op, mib, threads, cycles):
    data = hashlib.shake_256(b"three-way").digest(mib * MIB)
    expected = hashlib.sha256(data).digest()
    stamp = 1700000000000000011
    arms = ["rust", "blood", "backport"]
    orders = list(permutations(arms)) * cycles
    random.Random(62).shuffle(orders)
    rows = []
    for order in orders:
        row = {}
        for arm in order:
            src.write_bytes(data)
            src.chmod(0o640)
            os.utime(src, ns=(stamp, stamp))
            if digest(src) != expected or os.path.lexists(dst):
                raise ValueError("invalid trial state")
            cmd = [BIN / f"{op}-{arm}", *(["-j4"] if threads == 4 else []), src, dst]
            start = time.perf_counter_ns()
            p = subprocess.run(cmd, check=True, capture_output=True, timeout=120)
            row[arm] = time.perf_counter_ns() - start
            if p.stdout or p.stderr or digest(dst) != expected:
                raise ValueError(f"{op}-{arm} output mismatch")
            if op == "cp" and digest(src) != expected:
                raise ValueError("changed source")
            if op == "mv" and os.path.lexists(src):
                raise ValueError("source still present")
            for path in ([dst, src] if op == "cp" else [dst]):
                st = path.stat()
                if st.st_mtime_ns != stamp or st.st_mode & 0o7777 != 0o640 or st.st_size != len(data):
                    raise ValueError(f"{arm} metadata mismatch")
            dst.unlink()
        rows.append(row)
    medians = {arm: statistics.median(r[arm] for r in rows) / 1e6 for arm in arms}
    ratios = {arm: statistics.median(r["rust"] / r[arm] for r in rows) for arm in arms}
    return dict(operation=op, mib=mib, threads=threads, checked=True, samples_ns=rows,
                median_ms=medians, speedup_vs_rust=ratios, sha256=expected.hex())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-parent", default="/tmp")
    p.add_argument("--dest-parent", default="/dev/shm")
    p.add_argument("--mib", nargs="+", type=int, default=[64, 256])
    p.add_argument("--cycles", type=int, default=2)
    a = p.parse_args()
    if min(*a.mib, a.cycles) <= 0 or "puma" in (os.uname().nodename + os.getenv("SLURM_JOB_NODELIST", "")).lower():
        p.error("positive sizes and cycles required outside Puma")
    with tempfile.TemporaryDirectory(dir=a.source_parent) as l, tempfile.TemporaryDirectory(dir=a.dest_parent) as r:
        left, right = Path(l).resolve(), Path(r).resolve()
        if left.stat().st_dev == right.stat().st_dev:
            p.error("use distinct filesystems for copied moves")
        if os.statvfs(right).f_bavail * os.statvfs(right).f_frsize < max(a.mib) * MIB:
            p.error("insufficient scratch space")
        for size in a.mib:
            for op in ("cp", "mv"):
                for jobs in (1, 4):
                    print("THREE", json.dumps(measure(left / "src", right / "dst", op, size, jobs,
                                                      a.cycles)), flush=True)
