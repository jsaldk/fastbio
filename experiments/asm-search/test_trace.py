#!/usr/bin/env python3
"""Compare trace.s with an independent, full-matrix affine Smith-Waterman."""
from ctypes import (CDLL, POINTER, addressof, c_int, c_uint64, c_uint8,
                    create_string_buffer, string_at)
from itertools import groupby
from pathlib import Path
import random
import subprocess as sp
import tempfile
import unittest


def reference(profile, target, query_ids, target_ids, second, target2, bias,
              opening, extension, fold, band=0):
    n, m = len(query_ids), len(target)
    h, ins, dele = ([[0] * (n + 1) for _ in range(m + 1)] for _ in range(3))
    best = iend = jend = 0

    def score(i, j):
        x = profile[n * target[j-1] + i-1] - bias
        if second is not None:
            x += second[n * target2[j-1] + i-1]
        return x

    for j in range(1, m + 1):
        for i in range(1, n + 1):
            if band and abs(i-j) > band:
                continue
            ins[j][i] = max(h[j][i-1]-opening, ins[j][i-1]-extension)
            dele[j][i] = max(h[j-1][i]-opening, dele[j-1][i]-extension)
            v = max(0, ins[j][i], dele[j][i], h[j-1][i-1] + score(i,j))
            h[j][i] = v
            if v > best:
                best, iend, jend = v, i, j
    if not best:
        return [0]*11, ""
    i, j, ids, ops = iend, jend, 0, []
    while i and j and h[j][i]:
        if h[j][i] == h[j-1][i-1] + score(i, j):
            ops.append("M")
            i -= 1
            j -= 1
            ids += query_ids[i] == target_ids[j]
        elif ins[j][i] == h[j][i] and (fold or second is not None or ins[j][i] > dele[j][i]):
            while True:
                ops.append("I")
                ext = ins[j][i] == ins[j][i-1] - extension
                i -= 1
                if not ext:
                    break
        else:
            while True:
                ops.append("D")
                ext = dele[j][i] == dele[j-1][i] - extension
                j -= 1
                if not ext:
                    break
    groups = [(op, len(list(run))) for op, run in groupby(reversed(ops))]
    cigar = "".join(f"{size}{op}" for op, size in groups)
    opens = sum(op != "M" for op, _ in groups)
    return [best, i+1, iend, j+1, jend, len(ops), ids, ops.count("M") - ids,
            opens, len(cigar), len(ops) - ops.count("M")], cigar


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        obj = Path(tmp.name) / "trace.o"
        lib = Path(tmp.name) / "trace.so"
        sp.run(["as", "--64", "--fatal-warnings", "--defsym", "VECTOR_TRACE=1", "-I", str(Path(__file__).parent), "-o", obj,
                Path(__file__).with_name("trace.s")], check=True)
        if sp.check_output(["nm", "-u", obj]).strip():
            raise AssertionError("unexpected external reference")
        # Only the test loader uses a DSO. The production object has no imports.
        screen = Path(tmp.name) / "screen.o"
        sp.run(["as", "--64", "--fatal-warnings", "-o", screen,
                Path(__file__).with_name("screen.inc")], check=True)
        endpoint = Path(tmp.name) / "endpoint.o"
        sp.run(["as", "--64", "--fatal-warnings", "-o", endpoint,
                Path(__file__).with_name("end.inc")], check=True)
        sp.run(["ld", "-shared", "-Bsymbolic", "-z", "noexecstack", "-o", lib, obj, screen, endpoint], check=True)
        cls.lib = CDLL(str(lib))
        cls.call = cls.lib.asm_sw_trace
        cls.call.argtypes = [POINTER(c_uint64), POINTER(c_uint64)]
        cls.call.restype = c_int
        cls.banded = cls.lib.asm_sw_trace_band
        cls.banded.argtypes = [*cls.call.argtypes, c_uint64]
        cls.banded.restype = c_int
        cls.end = cls.lib.asm_sw_end
        cls.end.argtypes = cls.banded.argtypes
        cls.end.restype = c_int
        cls.pack = cls.lib.screen_profile
        cls.pack.argtypes = [c_uint64, c_uint64, c_uint64]
        cls.pack.restype = None
        cls.peak = cls.lib.screen_peak
        cls.peak.argtypes = [POINTER(c_uint64), c_uint64]
        cls.peak.restype = c_int

    def check(self, profile, target, q, t, second=None, t2=None, bias=10,
              opening=5, extension=1, fold=False, internal=False, no_cigar=False, band=0):
        expected, text = reference(profile, target, q, t, second, t2, bias,
                                   opening, extension, fold, band)
        n, m = len(q), len(t)
        size = 8*(n+1) + n*m + n+m
        space = create_string_buffer(b"\xa5" * (size + 32))
        cap = 2*(n+m)+1
        cigar = create_string_buffer(b"\xa5" * (cap + 32))
        arrays = [(c_uint8 * len(data))(*data) if data is not None else None
                  for data in (profile, target, q, t, second, t2)]
        ptrs = [addressof(x) if x is not None else 0 for x in arrays]
        args = (c_uint64 * 16)(n, m, *ptrs, bias, opening, extension,
                               0 if internal else addressof(space)+16, 0 if internal else size,
                               0 if no_cigar else addressof(cigar)+16, 0 if no_cigar else cap,
                               int(fold))
        if n >= 32 and m and second is None and not band:
            stride = (n+31) & -32
            packed = create_string_buffer(21*stride)
            rows = create_string_buffer(b"\xa5" * (2*stride+32))
            self.pack(addressof(packed), args[2], n)
            saved = args[11]
            args[11] = addressof(rows)+16
            peak = self.peak(args, addressof(packed))
            args[11] = saved
            self.assertEqual(peak, min(expected[0],255-bias))
            self.assertEqual(rows.raw[:16] + rows.raw[16+2*stride:32+2*stride], b"\xa5"*32)
        if not band:
            for stop in (0,expected[0]):
                result = (c_uint64 * 11)(*[123]*11)
                self.assertEqual(self.end(args, result, stop), 0)
                self.assertEqual([result[i] for i in (0,2,4)],
                                 [expected[i] for i in (0,2,4)])
        output = (c_uint64 * 11)(*[123]*11)
        status = self.banded(args, output, band) if band else self.call(args, output)
        self.assertEqual(status, 0)
        if no_cigar:
            expected[9] = 0
        else:
            self.assertEqual(string_at(args[13], len(text)+1), text.encode()+b"\0")
        self.assertEqual(list(output), expected)
        for buf, length in ((space, size), (cigar, cap)):
            self.assertEqual(buf.raw[:16], b"\xa5"*16)
            self.assertEqual(buf.raw[length+16:length+32], b"\xa5"*16)
        return text

    def test_examples(self):
        for q, t, cigar in [
            ([], [], ""), ([0], [1], ""), ([0], [0,0], "1M"),
            ([0]*5 + [1]*3 + [2]*5, [0]*5 + [2]*5, "5M3I5M"),
            ([0]*5 + [2]*5, [0]*5 + [1]*3 + [2]*5, "5M3D5M"),
            ([0]*128, [0]*128, "128M"),
            ([0]*33001, [0], "1M"), ([0], [0]*33001, "1M"),
        ]:
            p = [16 if x == r else 0 for r in range(21) for x in q]
            self.assertEqual(self.check(p, t, q, t, internal=True), cigar)
        self.check([255]*21*140, [0]*140, [0]*140, [0]*140,
                   [255]*21*140, [1]*140, bias=0)

    def test_random(self):
        rng = random.Random(261228)
        for idx in range(820):
            n, m = rng.randrange(1, 115), rng.randrange(1, 67)
            def seq(k):
                return [rng.randrange(21) for _ in range(k)]
            p, t, qids, tids = seq(n*21), seq(m), seq(n), seq(m)
            p2, t2, bias = (seq(n*21), seq(m), 20) if idx % 3 == 2 else (None, None, 10)
            opening = rng.randrange(1, 10)
            self.check(p, t, qids, tids, p2, t2, bias, opening,
                       rng.randrange(1, opening+1), idx % 3 == 1, idx % 7 == 0, idx % 5 == 0)

    def test_stripe_gaps(self):
        for size in (32,33,63,64,65,191,385,511):
            q = [0]*20 + [1]*(size-40 if size>40 else 1) + [2]*20
            if size < 41:
                q = [0]*12 + [1]*(size-24) + [2]*12
            t = [0]*20 + [2]*20
            for opening, extension in ((11,1),(3,3),(1,1)):
                for value in (15, 23):
                    p = [value if x == r else 0 for r in range(21) for x in q]
                    self.check(p,t,q,t,bias=10,opening=opening,extension=extension)
        # Multiple lane boundaries with a non-saturating carried gap.
        q = [0]*12 + [1]*60 + [2]*12
        self.check([19 if x == r else 0 for r in range(21) for x in q],
                   [0]*12+[2]*12, q, [0]*12+[2]*12, bias=10, opening=11, extension=1)

    def test_band(self):
        rng = random.Random(20261228)
        for i in range(240):
            n = rng.randint(2, 100)
            m = max(1,n+rng.randint(-6,6))
            width = max(1,abs(n-m)) + i%5
            q = rng.choices(range(5), k=n)
            t = rng.choices(range(5), k=m)
            p = [16 if x == r else 6 for r in range(21) for x in q]
            self.check(p,t,q,t,opening=3+i%9,extension=1,band=width)
            second = [12 if x == r else 8 for r in range(21) for x in q]
            self.check(p,t,q,t,second,t,bias=20,opening=3+i%9,extension=1,
                       fold=True,band=width)
        # A narrow band excludes a run of insertions and deletions.
        q = [0]*8 + [1]*6 + [2]*10 + [3]*8
        t = [0]*8 + [2]*10 + [4]*6 + [3]*8
        p = [17 if x == r else 3 for r in range(21) for x in q]
        narrow = self.check(p,t,q,t,opening=11,band=1)
        wide = self.check(p,t,q,t,opening=11,band=8)
        self.assertNotEqual(narrow,wide)

    def test_endpoint_lanes(self):
        rng = random.Random(1903)
        for n in (32,33,47,63,64,65,191,321,384,385,519):
            q = rng.choices(range(8), k=n)
            t = q[8:] + [1]*80 + q[:55]
            p = [16 if x == r else 6 for r in range(21) for x in q]
            self.check(p,t,q,t,opening=11)
            self.check(p,t,q,t,p,t,bias=20,opening=10)
        self.check([255]*21*140,[0]*140,[0]*140,[0]*140,bias=0)
        data = (c_uint8 * 4)(1,2,3,4)
        buf = create_string_buffer(8192)
        args = (c_uint64 * 16)(64,0,addressof(data),0,addressof(data),0,0,0,
                               1,11,1,addressof(buf),8192,0,0,0)
        result = (c_uint64 * 11)(*[123]*11)
        self.assertEqual(self.end(args,result,0),0)
        self.assertEqual(list(result),[0]*11)

    def test_bounds(self):
        data = (c_uint8 * 21)(*[2]*21)
        x = addressof(data)
        buf = create_string_buffer(19)
        cigar = create_string_buffer(5)
        args = (c_uint64 * 16)(1, 1, x, x, x, x, 0, 0, 1, 5, 1,
                               addressof(buf), 19, addressof(cigar), 5, 0)
        out = (c_uint64 * 11)()
        self.assertEqual(self.call(args, out), 0)
        for offset, value, error in [(0, 1 << 31, -22), (2, 0, -22), (6, x, -22),
                                     (7, x, -22), (8, 256, -22), (9, 0, -22),
                                     (10, 0, -22), (12, 18, -28), (14, 4, -28), (15, 2, -22)]:
            old = args[offset]
            args[offset] = value
            self.assertEqual(self.call(args, out), error)
            args[offset] = old
        data[0] = 21
        self.assertEqual(self.call(args, out), -22)
        args[11] = 0
        self.assertEqual(self.call(args, out), -22)
        self.assertEqual(self.call(None, out), -22)
        self.assertEqual(self.call(args, None), -22)


if __name__ == "__main__":
    unittest.main()
