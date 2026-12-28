#!/usr/bin/env python3
"""Guarded native differential tests for many.s.

Run python3 -B check_many.py from experiments/asm-search. Pass fastscore.s
as an optional positional argument to test that fallback instead of the
original ungapped.S. --bench reports kernel-only paired synthetic timings.
Test the 384-cell carry blocks against a selected fused scorer with
python3 -B check_many.py --long --knob 4 --bench fastscore.s
"""
import argparse
import ctypes as c
import mmap
from pathlib import Path
import random
import statistics
import struct
import subprocess as sp
import tempfile
import time

HERE = Path(__file__).resolve().parent
STOCK = HERE.parents[1] / "tools/foldseek-fast/asm/ungapped.S"
PAGE = mmap.PAGESIZE
PTR, SIZE, BYTE = c.c_void_p, c.c_size_t, c.c_uint8
protect = c.CDLL(None, use_errno=True).mprotect
protect.argtypes = [PTR, SIZE, c.c_int]
protect.restype = c.c_int


def guard(addr, size, mode=0):
    if protect(addr, size, mode):
        raise OSError(c.get_errno(), "mprotect")


class Region:
    def __init__(self, data, right, writable=False):
        n = len(data)
        span = ((max(n, 1) + PAGE - 1) // PAGE) * PAGE
        self.area = mmap.mmap(-1, span + 2 * PAGE)
        addr = c.addressof(BYTE.from_buffer(self.area))
        guard(addr, PAGE)
        guard(addr + PAGE + span, PAGE)
        pos = PAGE + (span - n if right else 0)
        self.ptr = addr + pos
        self.area[pos:pos+n] = data
        if not writable:
            guard(addr + PAGE, span, mmap.PROT_READ)


# Test-only batch loop around fs_asm_score. Both benchmark arms run
# entirely in native code with one ctypes crossing per batch.
CONTROL = """
.intel_syntax noprefix
.text
.global many_control
many_control:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbp,rsp
    mov r12,rcx
    mov r13,r8
    mov r14,r9
    mov r15,rdi
    mov rbx,rsi
    sub rsp,rsi
    sub rsp,16
    and rsp,-32
    mov [rsp],edx
    test r13,r13
    jz done
next:
    mov rdi,r15
    mov rsi,rbx
    mov edx,[rsp]
    mov rcx,[r12]
    mov r8,[r12+8]
    lea r9,[rsp+8]
    call fs_asm_score
    test eax,eax
    js end_control
    mov [r14],al
    inc r14
    add r12,16
    dec r13
    jnz next
done:
    xor eax,eax
end_control:
    mov rsp,rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
.section .note.GNU-stack,"",@progbits
"""


def build(tmp, scorer, long_mode, knob, wide=False, peak=False):
    control = tmp/"control.s"
    control.write_text(CONTROL)
    objects = []
    sources = [HERE/"many.s", scorer, control]
    if long_mode:
        sources.append(HERE/"longmany.s")
    if wide:
        sources.append(HERE/"widest.s")
    for i, src in enumerate(sources):
        obj = tmp/f"part{i}.o"
        options = ["--defsym", f"KNOB={knob}"] if src == scorer else []
        if peak and src.name in ("many.s", "longmany.s", "widest.s"):
            options += ["-I", HERE, "--defsym", "PEAK8=1"]
        sp.run(["as", "--64", "--fatal-warnings", *options, src, "-o", obj], check=True)
        objects.append(obj)
    lib = tmp/"scores.so"
    sp.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", *objects,
            "-o", lib], check=True)
    obj = c.CDLL(str(lib))
    pair = obj.many_control, (obj.fs_asm_long_many if long_mode else obj.fs_asm_many)
    if wide:
        pair = obj.many_control, obj.fs_asm_wide_many
    for func in pair:
        func.argtypes = [PTR, SIZE, BYTE, PTR, SIZE, PTR]
        func.restype = c.c_int
    return pair


def scalar(profile, n, bias, target):
    if not n:
        return 0
    state = bytearray(n+1)
    best = 0
    for symbol in target:
        if symbol > 20:
            return -1
        off = symbol * n
        for i in range(n-1, -1, -1):
            value = max(0, min(255, state[i] + profile[off+i]) - bias)
            state[i+1] = value
            best = max(best, value)
    return best


def batch(profile, bias, targets, right):
    p = Region(profile, right)
    data = [Region(t, right) for t in targets]
    d = Region(b"".join(struct.pack("<QQ", buf.ptr, len(t))
                        for buf, t in zip(data, targets)), right)
    out = Region(bytes([0xfe]) * len(data), right, True)
    args = p.ptr, len(profile)//21, bias, d.ptr, len(data), out.ptr
    return args, (p, data, d, out)  # hold the mappings through all calls


def cases(long_mode):
    rng = random.Random(261228)

    def random_bytes(limit, n):
        return bytes(rng.randrange(limit) for _ in range(n))

    yield b"", 3, [b"\xff", b"", b"\x15"]
    yield bytes(21), 9, []
    for n in [1, 2, 15, 16, 17, *(s+d for s in range(32, 385, 32)
                                  for d in (-1, 0, 1)), 473, 710, 4097, 33001]:
        p = random_bytes(31, 21*n)
        t = random_bytes(21, 43 if n <= 710 else 3)
        yield p, 20, [b"", t, t, b"", t, t[::-1], t[:1], t, t[:3]]
        yield p, 20, [t, t[:2], b"\x14", b"\x00"]
        yield p, 20, [t]
        yield p, 20, [t, t + b"\x15", t]
        yield p, 20, [t + b"\xff", t[:1]]
        # Only the very last position is positive. Padded lanes must
        # never feed this score back into the first position.
        p = bytearray(21*n)
        p[n-1] = 127
        p[20*n] = 101
        yield p, 2, [b"\0\x14", b"\x14\0", b"\0", b"\x14"]
    # Reach and then leave the unsigned cap. Check exact signed limits,
    # large-bias fallback and an outlier in the very last profile byte.
    for n in (3, 64, 193, 384, 385, 768, 1536, 1537):
        for bias in (0, 7, 126, 128, 129, 250):
            p = bytearray([min(255, bias+127)]) * (21*n)
            p[n:2*n] = bytes(n)
            p[n*20:] = bytes([min(255, bias+1)]) * n
            t = [b"\x00\x00\x01\x14", b"\x14\x00\x00", b"\x01"*3, b"\x00"*4, b""]
            yield p, bias, t
            p[-1] = 255
            yield p, bias, t + [b"\x14", b"\x14\x15"]
            yield p, bias, [b"\x14", b"\x00\x14"]
    for n in (1, 33, 128, 192, 193, 320, 384, 385):
        for bias in (0, 1, 126, 254, 255):
            p = b"\xff" * (21*n)
            yield p, bias, [b"\0", b"\x14"*6, b""]
            yield p, bias, [b"\0", b"\x14"*6 + b"\x15"]
    for n in (31, 32, 33, 63, 128, 159, 192, 193, 255, 321, 384):
        # One uninterrupted diagonal runs across both AVX halves and
        # all stripes. Each individual position contributes one point.
        p = bytearray(21*n)
        for i in range(n):
            p[(i % 21)*n+i] = 11
        t = bytes(i % 21 for i in range(n))
        yield p, 10, [t, t[::-1], t[1:], t[:-1], t]


    if long_mode:
        yield bytes(21*385), 20, []
        for width in range(1,25):
            for delta in (-63,0,1):
                n = width*64+delta
                p = random_bytes(31,21*n)
                yield p, 16, [random_bytes(21,k) for k in (3,19,68)]
                yield p, 5, [b"\x00"*120+b"\x15"]
        for n in (449,768,1291,1536):
            p = bytearray(21*n)
            # Unique peak crosses all four 128-bit lanes.
            for j in range(182):
                p[(j%21)*n+n-182+j] = 11
            yield p,10,[bytes(j%21 for j in range(182))]
        for width in range(1, 13):
            for delta in (-31, 0):
                n = 768 + 32*width + delta
                # Peaks exist only when two distinct target positions
                # preserve a diagonal across the selected block boundary.
                for boundary in (384, 768):
                    p = bytearray(21*n)
                    p[boundary-1] = 15
                    p[n+boundary] = 21
                    yield p, 10, [b"\0\x01", b"\x01\0", b"", b"\x01", b"\0\0\x01"]
                p = random_bytes(31, 21*n)
                yield p, 19, [random_bytes(21, k) for k in (3, 5, 33)]
        n = 1153
        t = bytes(i % 21 for i in range(n))
        p = bytearray(21*n)
        for i, symbol in enumerate(t):
            p[symbol*n+i] = 10 + (i % 7 == 0)
        yield p, 10, [t, t[:4], t[1:], b""]
        yield b"\xff" * (21*n), 0, [t, t + b"\x15"]


def check(pair, long_mode):
    total = 0
    for p, bias, targets in cases(long_mode):
        n = len(p)//21
        values = [scalar(p, n, bias, t) for t in targets]
        invalid = -1 in values
        for right in (False, True):
            args, keep = batch(p, bias, targets, right)
            for func in pair:
                c.memset(args[-1], 0xfe, len(targets))
                rc = func(*args)
                actual = c.string_at(args[-1], len(targets))
                if (rc != 0) != invalid or (not invalid and list(actual) != values):
                    raise AssertionError((func.__name__, n, bias, list(map(len, targets)),
                                          right, values, rc, list(actual)))
                total += 1
    print("PASS", total, "guarded batch calls against scalar reference")


def benchmark(pair, long_mode):
    rng = random.Random(561)
    sizes = [63, 128, 159, 192, 255, 320, 321, 384, 473, 710]
    if long_mode:
        sizes = [385, 416, 473, 512, 710, 768, 769, 1024, 1152, 1537, 2048, 4097]
    for n in sizes:
        p = bytes(rng.choices(range(23), k=21*n))
        targets = [bytes(rng.choices(range(21), k=rng.randrange(32, 620)))
                   for _ in range(256)]
        args, keep = batch(p, 14, targets, False)
        samples = [[], []]
        expected = None
        for repeat in range(8):
            for i in (repeat % 2, 1 - repeat % 2):
                start = time.perf_counter_ns()
                rc = pair[i](*args)
                elapsed = time.perf_counter_ns() - start
                actual = c.string_at(args[-1], len(targets))
                if rc or (expected is not None and actual != expected):
                    raise AssertionError((n, i, rc))
                expected = actual
                samples[i].append(elapsed)
        a, b = map(statistics.median, samples)
        print(f"synthetic n={n} loop_ns={a:.0f} many_ns={b:.0f} ratio={a/b:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer", type=Path, default=STOCK, nargs="?")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--long", action="store_true", help="use fs_asm_long_many")
    parser.add_argument("--knob", type=int, choices=range(5), default=0)
    parser.add_argument("--wide", action="store_true", help="dispatch AVX-512BW when available")
    parser.add_argument("--peak", action="store_true", help="signed saturating peak kernels")
    args = parser.parse_args()
    if args.wide:
        args.long = True
        from check_fastscore512 import supported
        args.wide = supported()
        print("AVX-512BW enabled on all CPUs", args.wide, flush=True)
    with tempfile.TemporaryDirectory() as work:
        functions = build(Path(work), args.scorer, args.long, args.knob, args.wide, args.peak)
        check(functions, args.long)
        if args.bench:
            benchmark(functions, args.long)
