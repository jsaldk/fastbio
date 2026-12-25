#!/usr/bin/env python3
"""Linux smoke test: python3 check_thread_budget.py target/release/fastgz.

Samples total live threads, including helpers. A sampled peak is a lower bound,
so keep the deterministic worker-budget unit tests as well.
"""
import gzip
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def quota_limit():
    root = Path("/sys/fs/cgroup")
    if (root / "cpu.max").is_file():
        quota, period = (root / "cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    elif (root / "cpu/cpu.cfs_quota_us").is_file():
        q, p = (int((root / f"cpu/cpu.cfs_{k}_us").read_text()) for k in ("quota", "period"))
        if q > 0:
            return max(1, q // p)
    return 24


def run(cmd, payload, env, limit):
    # Drain stdout and feed actual pipes while the main thread watches /proc.
    peak = 0
    with ThreadPoolExecutor(1) as pool, subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        status = Path(f"/proc/{proc.pid}/status")
        io = pool.submit(proc.communicate, payload, timeout=60)
        try:
            while not io.done():
                try:
                    for line in status.read_text().splitlines():
                        if line.startswith("Threads:"):
                            peak = max(peak, int(line.split()[1]))
                            break
                except (FileNotFoundError, ProcessLookupError):
                    break
                time.sleep(0.0005)
            data, _ = io.result()
        finally:
            if proc.poll() is None:
                proc.kill()
    label = "pipe" if payload is not None else "file"
    print(f"{label} {' '.join(map(str, cmd))}  peak={peak} limit={limit}", flush=True)
    if proc.returncode or not 1 <= peak <= limit:
        raise RuntimeError(f"exit={proc.returncode}, sampled peak={peak}, limit={limit}")
    return data


def main(binary):
    cpus = sorted(os.sched_getaffinity(0))
    data = random.Random(2026).randbytes(4 << 20)
    # Requested threads, stdin, BGZF, Slurm limit, affinity restriction.
    cases = [
        (None, False, False, None, None), (0, True, True, None, None),
        (1, True, False, None, None), (2, False, True, None, None),
        (16, False, False, None, None), (24, True, True, None, None),
        (64, False, True, None, None), (64, True, False, None, None),
        (64, True, True, 6, None), (0, False, True, None, 4),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "input"
        raw.write_bytes(data)
        gz = raw.with_suffix(".gz")
        for threads, pipe, bgzf, slurm, affinity in cases:
            env = os.environ.copy()
            job = int(env.get("SLURM_CPUS_PER_TASK") or 0) or 24
            if slurm:
                job = min(job, slurm)
                env["SLURM_CPUS_PER_TASK"] = str(job)
            allowed = cpus[:affinity]
            limit = min(24, job, len(allowed), quota_limit(), threads or 24)
            args = [binary, "-c"] + ([] if threads is None else [f"-p{threads}"])
            enc = args + ["-1", "--bgzf" if bgzf else "-b64K"]
            dec = args + ["-d"]
            if not pipe:
                enc.append(raw)
                dec.append(gz)
            try:
                if affinity:
                    os.sched_setaffinity(0, allowed)
                packed = run(enc, data if pipe else None, env, limit)
                if bgzf and packed[12:16] != b"BC\x02\x00":
                    raise RuntimeError("BGZF header missing")
                if gzip.decompress(packed) != data:
                    raise RuntimeError("reference decoder mismatch")
                if not pipe:
                    gz.write_bytes(packed)
                if run(dec, packed if pipe else None, env, limit) != data:
                    raise RuntimeError("fastgz decoder mismatch")
            finally:
                if affinity:
                    os.sched_setaffinity(0, cpus)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
