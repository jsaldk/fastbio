"""Portable fixture writer and direct scan oracle for the standalone programs."""
import argparse
import hashlib
import random
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from array import array

MAX = sys.float_info.max
SPECIAL = [0.0, -0.0, 3.0, -3.0, float("nan"), MAX, float("inf"),
           -float("inf"), 1.0, 1.0, 5e-324, -5e-324]


def fixture(n, rounds, style):
    rng = random.Random(10923 + n)
    count = n * (n - 1) // 2
    if style == "special":
        dist = array("d", (rng.choice(SPECIAL) for _ in range(count)))
    elif style == "ties":
        dist = array("d", [0.25]) * count
    else:
        dist = array("d", (rng.randrange(1000) * 0.001 for _ in range(count)))
    masks = []
    for r in range(rounds):
        if style == "dense":
            p = 0.95 - 0.5 * r / rounds
        elif style == "sparse":
            p = 0.05
        elif r == 0:
            p = 0.0
        elif r == 1:
            p = 1.0
        elif r == 2:
            masks.append(bytes([0] * max(0, n-2) + [1] * min(2, n)))
            continue
        else:
            p = rng.random()
        masks.append(bytes(int(rng.random() < p) for _ in range(n)))
    wire = dist[:]
    if sys.byteorder == "big":
        wire.byteswap()
    payload = struct.pack("<QQ", n, rounds) + wire.tobytes() + b"".join(masks)
    return payload, dist, masks


def oracle(n, dist, masks):
    out = bytearray()
    for active in masks:
        for i in range(n):
            pos, best = 0, MAX
            if active[i]:
                for j in (*range(i + 1, n), *range(i)):
                    if not active[j]:
                        continue
                    a, b = (i, j) if i < j else (j, i)
                    d = dist[a * (2*n - a - 1)//2 + b - a - 1]
                    if d < best:
                        pos, best = j, d
            out.extend(struct.pack("<Qd", pos, best))
    return bytes(out)


def check(programs):
    total = 0
    cases = 0
    for n in (1, 2, 3, 8, 16, 17, 18, 19, 32, 63, 128):
        for style in ("ties", "special", "random"):
            payload, dist, masks = fixture(n, 12, style)
            expected = oracle(n, dist, masks)
            for program in programs:
                actual = subprocess.check_output([program], input=payload, timeout=15)
                if actual != expected:
                    raise RuntimeError(f"{program} mismatch at {n=} {style=}")
            total += n * len(masks)
            cases += 1
    for program in programs:
        for data in (b"", struct.pack("<QQ", 0, 3), struct.pack("<QQ", 8, 0),
                     struct.pack("<QQ", 1, 1) + b"\x02", payload[:-1], payload + b"!"):
            proc = subprocess.run([program], input=data, stdout=subprocess.DEVNULL, timeout=15)
            if proc.returncode != 2:
                raise RuntimeError(f"{program} malformed input returned {proc.returncode}")
    print(f"{cases} fixtures, {total} records byte-exact each, 6 rejected inputs each")


def measure(program, source):
    source.seek(0)
    with tempfile.TemporaryFile() as out:
        start = time.monotonic_ns()
        child = subprocess.run(["./measure", program], stdin=source, stdout=out,
                               stderr=subprocess.PIPE, check=True)
        elapsed = (time.monotonic_ns() - start) / 1e6
        peak_kib, = struct.unpack("<Q", child.stderr)
        out.seek(0)
        return elapsed, peak_kib, hashlib.sha256(out.read()).hexdigest()


def bench(programs):
    for style, rounds in (("dense", 1), ("dense", 48), ("sparse", 48)):
        n = 1024
        payload, _, _ = fixture(n, rounds, style)
        runs = {p: [] for p in programs}
        with tempfile.TemporaryFile() as source:
            source.write(payload)
            source.flush()
            target = measure("./full", source)[2]
            for i in range(8):
                for program in (programs if i % 2 else programs[::-1]):
                    t, rss, digest = measure(program, source)
                    if digest != target:
                        raise RuntimeError(f"{program} differs from full scan")
                    if i:
                        runs[program].append((t, rss))
        print(f"{style} {n=} {rounds=} sha256={target}")
        for program, results in runs.items():
            ms = statistics.median(t for t, _ in results)
            peak = max(rss for _, rss in results)
            print(f"{program} median_ms={ms:.3f} maxrss_KiB={peak}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="*", default=["./full", "./nearest"])
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    if args.bench:
        bench(args.programs)
    else:
        check(args.programs)
