"""Verify the optional FAST_WRAP assembly path against its unchanged build."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess as sp
import tempfile
import time

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build" / "wrap"
RNG = random.Random(261228)
AA = b"ACDEFGHIKLMNPQRSTVWY"


def run(exe, q, t, k, threads=1):
    args = [exe, q, t, str(threads), str(k), "15", "0"]
    if exe.name == "foldseek-align":
        args += [q, t]
    start = time.perf_counter_ns()
    proc = sp.run(args, stdout=sp.PIPE, stderr=sp.PIPE, timeout=90)
    return (time.perf_counter_ns()-start)/1e9, proc.returncode, proc.stdout, proc.stderr


def both(q, t, k, command, status=0):
    a, b, tiny = [BUILD / p / command for p in ("baseline", "fast", "small")]
    gold = run(a, q, t, k)
    if gold[1] != status or (status == 0 and k and not gold[2]):
        raise AssertionError((command, "baseline", status, gold[1], gold[3][:100]))
    for exe in (b, tiny):
        actual = run(exe, q, t, k)
        if actual[1] != status or (status == 0 and actual[2:] != gold[2:]):
            raise AssertionError((command, exe, status, actual[1], actual[3][:100]))
    return len(gold[2])


def checks(work):
    q, t = work/"q.fa", work/"t.fa"
    # Width and header padding cover every possible stop in a vector.
    seq = bytes(RNG.choices(AA, k=167))
    q.write_bytes(b">q " + b"q"*118 + b"\r\n" + seq + b"\n")
    for command in ("mmseqs-align", "foldseek-align"):
        raw = bytearray()
        for i in range(64):
            sep = (b"\n", b"\r\n", b"\r")[i % 3]
            raw += b">r%d " % i + b"x"*(64+i) + sep
            tail = (b"\t", b" ", sep, b"")[i % 4]
            raw += seq[:i] + tail + seq[i:i+1].lower() + seq[i+1:] + sep
        t.write_bytes(bytes(raw).rstrip(b"\r\n"))
        size = both(q, t, 64, command)
        both(q, t, 0, command)
        print(command, "valid byte comparison", size, flush=True)
        for i in range(32):
            for bad in (b">t " + b"x"*(32+i) + b"\0" + b"x"*70 + b"\n" + seq,
                        b">t\n" + seq[:i] + b"!" + seq,
                        b">t\n" + seq[:32+i] + b">wrong\n" + seq):
                t.write_bytes(bad)
                both(q, t, 0, command, 2)
        print(command, "96 negative cases passed", flush=True)


def timed(q, t, k, command, pairs):
    threads = min(4, len(os.sched_getaffinity(0)))
    exe = [BUILD / d / command for d in ("baseline", "fast")]
    _, status, expected, _ = run(exe[0], q, t, k)
    if status or bool(expected) != bool(k):
        raise AssertionError("baseline output")
    times = [[], []]
    for i in range(pairs+1):
        for j in ((1, 0) if i % 2 else (0, 1)):
            elapsed, status, output, _ = run(exe[j], q, t, k, threads)
            if status or output != expected:
                raise AssertionError((command, j, k, i, status, len(output)))
            if i:
                times[j].append(elapsed)
    print("WRAP", json.dumps(dict(command=command, k=k, threads=threads, pairs=pairs,
          size=t.stat().st_size, rows=expected.count(b"\n"), baseline=statistics.median(times[0]),
          fast=statistics.median(times[1]), sha256=hashlib.sha256(expected).hexdigest(),
          paired_ratio=statistics.median(a/b for a,b in zip(*times)))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-only", action="store_true", help="skip pinned input benchmark")
    opts = parser.parse_args()
    for name in ("baseline", "fast", "small"):
        for tool in ("mmseqs-align", "foldseek-align"):
            if not os.access(BUILD / name / tool, os.X_OK):
                parser.error(f"Missing executable {name}/{tool}. Build and test with bash verify_wrap.sh")
    with tempfile.TemporaryDirectory() as d:
        wd = Path(d)
        checks(wd)
        if opts.fixtures_only:
            raise SystemExit(0)
        q, t = wd/"first8.fa", ROOT/"build"/"stock"/"DB.fasta"
        queries = (t.parent/"QUERY.fasta").read_bytes().split(b">")[1:9]
        if len(queries) != 8:
            raise ValueError("eight queries required")
        q.write_bytes(b"".join(b">"+s for s in queries))
        # K=0 isolates repeated read/decode work. K=300 includes actual scoring.
        timed(q, t, 0, "mmseqs-align", 10)
        timed(q, t, 300, "mmseqs-align", 6)
