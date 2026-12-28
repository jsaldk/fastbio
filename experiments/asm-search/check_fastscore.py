#!/usr/bin/env python3
"""Native guard-page and byte-score tests for the five fs_asm_score variants."""
import ctypes as c
import mmap
from pathlib import Path
import random
import subprocess as sp
import sys
import tempfile

U8 = c.c_uint8
PTR = c.c_void_p
SIZE = c.c_size_t
PAGE = mmap.PAGESIZE
protect = c.CDLL(None, use_errno=True).mprotect
protect.argtypes = [PTR, SIZE, c.c_int]
protect.restype = c.c_int


def guard(ptr, length, flags=0):
    if protect(ptr, length, flags):
        raise OSError(c.get_errno(), "mprotect")


class Region:
    def __init__(self, data, right, readonly=True):
        n = len(data)
        pages = (max(n, 1) + PAGE-1)//PAGE
        length = pages*PAGE
        self.area = mmap.mmap(-1, length + 2*PAGE)
        start = c.addressof(U8.from_buffer(self.area))
        guard(start, PAGE)
        guard(start+PAGE+length, PAGE)
        pos = PAGE + (length-n if right else 0)
        self.area[pos:pos+n] = data
        self.ptr = start+pos
        if readonly:
            guard(start+PAGE, length, mmap.PROT_READ)


def build(out, k):
    source = Path(__file__).with_name("fastscore.s")
    obj = out / f"k{k}.o"
    dll = obj.with_suffix(".so")
    sp.run(["as", "--64", "--fatal-warnings", "--defsym", f"KNOB={k}",
            str(source), "-o", str(obj)], check=True)
    sp.run(["ld", "-shared", "-z", "noexecstack", str(obj), "-o", str(dll)], check=True)
    fn = c.CDLL(str(dll)).fs_asm_score
    fn.argtypes = [PTR, SIZE, U8, PTR, SIZE, PTR]
    fn.restype = c.c_int
    return fn


def reference(p, n, bias, target):
    if not n or not target:
        return 0
    if max(target) > 20:
        return -1
    # Follow whole diagonals independently, clamp the global best only.
    best = 0
    for diag in range(1-len(target), n):
        s = 0
        for i in range(max(0, diag), min(n, diag + len(target))):
            s = max(0, s + p[target[i-diag]*n+i] - bias)
            best = max(best, s)
    return min(best, 255-bias)


def cases():
    rng = random.Random(261228)
    sizes = [*range(1, 34), *(v+d for v in range(64, 514, 32) for d in (-1, 0, 1)),
             591, 768, 1024, 4095, 4096, 4097, 33001]
    for n in sizes:
        limit = 7 if n > 1024 else 19
        t = bytes([20, 0] + [rng.randrange(21) for _ in range(limit)])
        yield bytes(rng.randrange(45) for _ in range(n*21)), n, 28, t
        yield bytes(rng.randrange(16) for _ in range(n*21)), n, 9, t[:3]
    for n in (1, 16, 17, 31, 32, 33, 65, 128, 129, 256, 257, 320, 321, 509):
        for bias in (0, 4, 27, 128, 254, 255):
            profile = bytes([255]) * (21*n)
            yield profile, n, bias, bytes([20])*33
            yield profile, n, bias, bytes(63) + b"\x15"
        # Put the unique maximum on either boundary of the fused rectangle.
        for off in (0, 1, 2, n-1, n-2, n-3):
            if 0 <= off < n:
                p = bytearray(n*21)
                p[off] = 9
                for length in (4, 5, 6, 7, 8):
                    yield bytes(p), n, 2, bytes([0] + [1]*(length-1))
                    yield bytes(p), n, 2, bytes([1]*(length-1) + [0])
    yield b"", 0, 1, b"\xff"
    yield bytes(21), 1, 1, b""


def main():
    variants = [int(x) for x in sys.argv[1:]] or list(range(5))
    if not set(variants) <= set(range(5)):
        raise ValueError("use KNOB values 0..4")
    with tempfile.TemporaryDirectory() as tmp:
        functions = [(k, build(Path(tmp), k)) for k in variants]
        checks = 0
        for p, n, bias, t in cases():
            expected = reference(p, n, bias, t)
            for right in (False, True):
                profile = Region(p, right)
                target = Region(t, right)
                work = Region(b"\xfe"*(n+1), right, False)
                for k, fn in functions:
                    c.memset(work.ptr, 254, n+1)
                    actual = fn(profile.ptr, n, bias, target.ptr, len(t), work.ptr)
                    if actual != expected:
                        raise AssertionError((k, n, bias, t[:10], right, expected, actual))
                    checks += 1
        print(f"PASS: {checks} score and guarded-buffer checks for KNOB {variants}")


if __name__ == "__main__":
    main()
