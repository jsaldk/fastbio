"""Paired CPU benchmark and exact differential tests for the AVX2 3Di encoder."""
import ctypes as C
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["-O3", "-std=gnu11", "-fPIC", "-fno-fast-math", "-fno-math-errno",
         "-fno-trapping-math", "-DNDEBUG", "-Wall", "-Wno-unused-function", "-Wno-psabi",
         "-fno-ident", "-fno-stack-protector", "-mavx2", "-mfma", "-DLOL_3DI_FMA",
         "-ffp-contract=fast"]


def compile_encoder(tmp, bounded):
    out = Path(tmp) / ("bounded.so" if bounded else "original.so")
    extra = ["-DLOL_3DI_BOUNDS"] if bounded else []
    subprocess.run([os.environ.get("CC", "gcc"), *FLAGS, *extra, "-shared",
                    ROOT / "csrc/lol_3di.c", "-o", out, "-lm"], check=True)
    fn = C.CDLL(str(out)).lol_threedi_fma
    fn.argtypes = [C.c_int] + [C.c_void_p]*5
    fn.restype = None
    return fn


def read_pdb(path):
    # Timing fixture only. First model and first ATOM chain, blank/A altloc.
    atoms, chain = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or line[16] not in " A":
            continue
        if chain is None:
            chain = line[21]
        if chain == line[21]:
            xyz = [float(line[i:i+8]) for i in (30, 38, 46)]
            atoms.setdefault(line[22:27], {})[line[12:16].strip()] = xyz
    return [[row.get(k, [math.nan]*3) for k in ("CA", "N", "C", "CB")]
            for row in atoms.values() if "CA" in row]


def check(entries, functions, repeats=0):
    size = len(entries)
    array = C.c_double * (3*size)
    *xyz, cb = [array(*(v for row in entries for v in row[k])) for k in range(4)]
    states = (C.c_uint8 * size)()
    tmp = array()

    def run(fn):
        C.memmove(tmp, cb, C.sizeof(tmp))
        fn(size, *xyz, tmp, states)

    run(functions[0])
    expected = bytes(states), bytes(tmp)
    run(functions[1])
    if expected != (bytes(states), bytes(tmp)):
        raise ValueError(f"3Di states or virtual centers differ at length {size}")
    if not repeats:
        return
    steps = max(1, int(4e6 / size**2))
    times = [[], []]
    for k in range(repeats):
        for j in (k % 2, 1-k % 2):
            start = time.perf_counter_ns()
            for _ in range(steps):
                run(functions[j])
            times[j].append((time.perf_counter_ns()-start)/1000/steps)
    x, y = map(median, times)
    print(f"n={size} steps={steps} baseline_us={x:.3f} candidate_us={y:.3f} speedup={x/y:.3f}x")


def stress(functions):
    rng = random.Random(920)
    count = 0
    for n in [0, 1, 7, 126, 127, 128, 129, 130, 131, 136, 137, 159, 160, 161, 162, 191, 192, 512, 1025]:
        for mode in range(9):
            rows = [[[rng.uniform(-50, 50) for _ in range(3)] for _ in range(4)] for _ in range(n)]
            for i, row in enumerate(rows):
                if mode == 1:
                    row[3] = [math.nan]*3
                if 2 <= mode <= 4 and rng.random() < 0.1:
                    row[mode-2] = [math.nan]*3
                if mode == 5:
                    row[3] = row[0]
                if mode == 6 and i >= 32:
                    row[:] = rows[i-32][:]
                if mode == 7 and rng.random() < 0.1:
                    row[3][0] = math.inf
                if mode == 8:
                    row[1] = [math.nan]*3
            check(rows, functions)
            count += 1
    print(f"synthetic encoder parity: {count}/{count}")


def main():
    flags = Path("/proc/cpuinfo").read_text().split()
    if not {"avx2", "fma"}.issubset(flags):
        sys.exit("requires a Linux AVX2 + FMA host")
    with tempfile.TemporaryDirectory() as tmp:
        functions = [compile_encoder(tmp, b) for b in (False, True)]
        stress(functions)
        for path in sorted((ROOT / "tests/data").glob("d*")) + list(map(Path, sys.argv[1:])):
            rows = read_pdb(path)
            if not rows:
                raise ValueError(f"{path} has no eligible atoms")
            print(path.name, end=" ", flush=True)
            check(rows, functions, 9)


if __name__ == "__main__":
    main()
