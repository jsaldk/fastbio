#!/usr/bin/env python3
"""Build AVX-512BW variants and compare guarded native runs with scalar diagonals."""
from pathlib import Path
import ctypes as c
import random
import subprocess as sp
import sys
import tempfile

from check_fastscore import PTR, SIZE, U8, Region, cases, reference


def build(out, fused, poll):
    source = Path(__file__).with_name("fastscore512.s")
    obj = out / f"avx512-f{fused}-p{poll}.o"
    dll = obj.with_suffix(".so")
    sp.run(["as", "--64", "--fatal-warnings", "--defsym", f"FUSED={fused}",
            "--defsym", f"POLL={poll}", str(source), "-o", str(obj)], check=True)
    sp.run(["ld", "-shared", "-z", "defs", "-z", "noexecstack", str(obj),
            "-o", str(dll)], check=True)
    fn = c.CDLL(str(dll)).fs_asm_score
    fn.argtypes = [PTR, SIZE, U8, PTR, SIZE, PTR]
    fn.restype = c.c_int
    return fn


def supported():
    # Linux advertises avx512f only when OS state management is enabled.
    required = {"avx2", "avx512f", "avx512bw"}
    flags = [set(line.split(":", 1)[1].split())
             for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("flags") and ":" in line]
    return bool(flags) and all(required <= f for f in flags)


def extra():
    rng = random.Random(261229)
    for n in range(65, 1026):
        # Every last-mask width and every target group suffix. Include
        # row 0 at the left guard and row 20 at the right guard.
        t = bytes([0, 20, 0, 20] + [rng.randrange(21) for _ in range(4+n%4)])
        yield rng.randbytes(21*n).translate(bytes(i % 25 for i in range(256))), n, 13, t
    for end in range(128, 1025, 64):
        for n in range(end-3, end+1):
            # The only nonzero score is a diagonal leaving the right
            # boundary after 1, 2, or 3 rows. Guard both profile ends.
            for k in (1, 2, 3):
                p = bytearray(n*21)
                t = [20, 0, 20, 0]
                for i in range(k):
                    p[t[i]*n+n-k+i] = 26
                yield bytes(p), n, 13, bytes(t)
    for n in (63, 128, 159, 255, 320, 321, 473, 710, 1024, 1025):
        # Invalid codes before saturation and at both sides of the
        # vectorized validation boundary after an early saturated hit.
        p = bytes([255]) * (21*n)
        for pos in (0, 1, 2, 3, 32, 63, 64, 95, 96, 127, 128, 192, 256):
            t = bytearray(257)
            t[pos] = 255
            yield p, n, 0, bytes(t)
        yield p, n, 23, bytes([20])*257


def main():
    with tempfile.TemporaryDirectory() as tmp:
        functions = {(f, p): build(Path(tmp), f, p) for f in (0, 1) for p in (0, 1)}
        if not supported():
            print("SKIP native tests (all variants linked, need AVX2 + AVX-512F/BW)")
            return 1 if "--require-isa" in sys.argv else 0
        checks = 0
        for corpus in (cases(), extra()):
            for p, n, bias, t in corpus:
                expected = reference(p, n, bias, t)
                for right in (False, True):
                    profile = Region(p, right)
                    target = Region(t, right)
                    work = Region(b"\xfe"*(n+1), right, False)
                    for variant, fn in functions.items():
                        c.memset(work.ptr, 254, n+1)
                        actual = fn(profile.ptr, n, bias, target.ptr, len(t), work.ptr)
                        if actual != expected:
                            raise AssertionError((variant, n, bias, t[:10], right, expected, actual))
                        checks += 1
        print(f"PASS {checks} AVX-512BW guarded comparisons for FUSED/POLL combinations")
        return 0


if __name__ == "__main__":
    sys.exit(main())
