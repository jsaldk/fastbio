#!/usr/bin/env python3
"""Native oracle for stats.s. Set STRICT_FP=1 to require identical doubles too."""

import ctypes as C
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile


class Result(C.Structure):
    _fields_ = [("bits", C.c_int64), ("evalue", C.c_double)]


# The oracle uses the host's math library, not the assembly approximations.
fma = C.CDLL("libm.so.6").fma
fma.argtypes = [C.c_double] * 3
fma.restype = C.c_double


def reference(mode, score, qlen, tlen, db):
    if mode:
        area_ln = math.log(float(max(10, qlen)) * float(max(10, tlen)))
        mu = max(30.0, min(115.0, 7.2 * area_ln + 16))
        bits = 0.5 * score - mu
        frac, whole = math.modf(bits)
        rounded = int(whole) + (frac >= 0.5) - (frac <= -0.5)
        return rounded, min(1e300, db * math.exp(-(0.0525 * bits + 4.70)))

    lam = 0.27359865037097330642
    k = 0.044620920658722244834
    bits = int(fma(lam, score, -math.log(k)) / math.log(2) + 0.5)
    alpha = 30.455610143099914211
    sigma = 29.602444874818868215
    shift = fma(1.5938724404943873658, score, -19.959867650284412122)
    root = math.sqrt(max(2 * alpha / lam, fma(alpha, score, -622.28684628915891608)))
    cov = max(2 * sigma / lam, fma(sigma, score, -601.81087985041381216))

    def term(n):
        d = float(n) - shift
        z = d / root
        p = 0.5 * math.erfc(-math.sqrt(0.5) * z)
        density = (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * z * z)
        return fma(d, p, root * density), p

    m, pm = term(db)
    n, pn = term(qlen)
    return bits, (k * math.exp(-lam * score)) * fma(m, n, cov * (pm * pn))


def render(mode, x):
    s = f"{x:.3E}"
    if mode:
        digits, exp = s.split("E")
        s = f"{digits}E{int(exp)}"
    return s.encode("ascii")


def doubles(rng):
    # Powers of ten, rounding carries, exact halfway cases of both parities,
    # and the exponent/subnormal boundaries.
    for x in (0.0, 1.0, 1.0625, 1.1875, 9.9999, 0.000099999, 1e99, 1e-100,
              5e-324, float.fromhex("0x1p-1022"), float.fromhex("0x1.fffffffffffffp1023")):
        yield x
        yield math.nextafter(x, 0.0)
        up = math.nextafter(x, math.inf)
        if math.isfinite(up):
            yield up
    for _ in range(4096):
        yield struct.unpack("=d", struct.pack("=Q", rng.randrange(0x7FF0000000000000)))[0]


def cases(rng):
    for score in [0, 1, 25, 26, 27, 28, 29, 50, 100, 229, 230, 231, 1000,
                  2600, 2700, 2710, 2726, 2727, 28500, 30000, 2**31 - 1]:
        for q, t, db in [(1, 1, 1), (10, 11, 42), (37, 5, 1_000_000),
                         (300, 450, 210_000_000), (5000, 5000, 2**63 - 1)]:
            yield 0, score, q, t, db
            yield 1, score, q, t, db
    for _ in range(3000):
        q, t = rng.randint(1, 2000), rng.randint(1, 2000)
        db = rng.choice((t, 1_000_000, 210_000_000, 2**40))
        yield 0, rng.randrange(2750), q, t, db
        yield 1, rng.randrange(29000), q, t, db


def check(lib):
    stats = lib.asm_hit_stats
    stats.argtypes = [C.c_int, C.c_int, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
    stats.restype = Result
    fmt = lib.asm_evalue_text
    fmt.argtypes = [C.c_int, C.c_void_p, C.c_double]
    fmt.restype = C.c_int
    rng = random.Random(261228)
    storage = C.create_string_buffer(66)
    out = C.byref(storage, 1)

    def reset():
        C.memset(storage, 0xCC, 66)

    def verify(expected, case):
        assert storage.raw == b"\xCC" + expected + b"\0" + b"\xCC" * (64 - len(expected)), (
            case, storage.raw, expected)

    count = 0
    for x in doubles(rng):
        for mode in (0, 1):
            reset()
            expected = render(mode, x)
            n = fmt(mode, out, x)
            verify(expected, (mode, x.hex()))
            assert n == len(expected)
            count += 1
    print(f"{count} exact binary64 formatting tests passed")

    changed = 0
    samples = []
    for i, case in enumerate(cases(rng), 1):
        reset()
        got = stats(*case, out)
        bits, evalue = reference(*case)
        assert got.bits == bits, (case, got.bits, bits)
        assert math.isclose(got.evalue, evalue, rel_tol=3e-11, abs_tol=1e-320), (
            case, got.evalue, evalue)
        verify(render(case[0], evalue), case)
        if got.evalue.hex() != evalue.hex():
            changed += 1
            if len(samples) < 3:
                samples.append((case, got.evalue.hex(), evalue.hex()))
    print(f"{i} exact bit-score and E-value text tests passed")
    print(f"{changed} binary64 E-value differences vs host libm", samples)

    for case in [(2, 5, 2, 2, 2), (-1, 5, 2, 2, 2), (0, -1, 2, 2, 2),
                 (1, 5, 0, 2, 2), (0, 5, 2, 0, 2), (1, 5, 2, 2, 0),
                 (0, 5, 2, 2, -1)]:
        reset()
        result = stats(*case, out)
        assert result.bits == -(2**63) and math.isnan(result.evalue)
        verify(b"", case)
    assert stats(0, 1, 2, 2, 2, None).bits == -(2**63)
    for x in (-1.0, -0.0, math.nan, math.inf):
        reset()
        assert fmt(0, out, x) == -22
        verify(b"", x)
    assert fmt(1, None, 1.0) == -22 and fmt(2, out, 1.0) == -22
    print("error handling passed")
    if os.getenv("STRICT_FP") == "1":
        assert changed == 0, samples


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O so assertions are enabled")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp, "stats.o")
        so = Path(tmp, "stats.so")
        source = Path(__file__).with_name("stats.s")
        subprocess.run(["as", "--64", "--fatal-warnings", source, "-o", obj], check=True)
        assert not subprocess.check_output(["nm", "-u", obj])
        subprocess.run(["ld", "-shared", "-z", "defs", "-z", "noexecstack", obj,
                        "-o", so], check=True)
        check(C.CDLL(str(so)))
