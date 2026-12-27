"""CPU checks for sweep logic. No GPU timing claims."""
import ctypes as C
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fixtures import jet2, mmseqs, pair_reference, ungapped_reference, Ungapped
from sweep import BASE, VARIANTS, build_case, measure, rename, signature


class SweepTest(unittest.TestCase):
    def test_select_one_symbol_and_preserve_parameter_and_instructions(self):
        ptx = ".visible .entry abc(.param .u32 abc_param_0) {ret;}\n.entry abcd(){}"
        self.assertEqual(rename(ptx, "abc"),
                         ("abc", "cutlass_abc", ptx.replace("abc(", "cutlass_abc(")))
        self.assertEqual(rename(".entry _Z11score_pairsPi(){}", "score_pairs")[1],
                         "cutlass__Z11score_pairsPi")
        for invalid in ("", ptx + ptx, ptx + ".entry cutlass_abc(){}"):
            with self.assertRaises(ValueError):
                rename(invalid, "abc")

    @staticmethod
    def sass(name):
        return f"Function : {name}\n /*0000*/ MOV; /* 0x23456789 */ /* 0x43210000 */"

    @staticmethod
    def log(name):
        return (f"ptxas info : Function properties for {name}\n"
                "   0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                "ptxas info : Used 32 registers, used 0 barriers")

    def test_dedup_needs_scheduling_and_resources(self):
        asm, log = self.sass("foo"), self.log("foo")
        key = signature(asm, log, "foo")
        self.assertIsNotNone(key)
        self.assertEqual(key, signature(self.sass("bar"), self.log("bar"), "bar"))
        self.assertNotEqual(key, signature(asm.replace("4321", "1111"), log, "foo"))
        self.assertNotEqual(key, signature(asm, log.replace("32", "16"), "foo"))
        self.assertIsNone(signature(asm, "", "foo"))
        with self.assertRaises(ValueError):
            signature("", log, "foo")

    def test_build_matrix(self):
        calls = []

        def fake_run(cmd, *args):
            if cmd == "ptxas":
                src = args[-3].read_text()
                entry = src.split()[1].split("(")[0]
                calls.append((entry, args[1]))
                return self.log(entry)
            return self.sass(args[-2])

        with tempfile.TemporaryDirectory() as td, patch("sweep.run", fake_run):
            builds = build_case(jet2(), ".entry score_pairs(){}", "90",
                                Path(td) / "jet", "ptxas", "cuobjdump")
        self.assertEqual(len(builds), 4)
        self.assertEqual(set(calls), {(prefix + "score_pairs", level)
                                     for prefix in ("", "cutlass_") for level in ("-O2", "-O3")})

    def test_rotation_and_duplicate_parity(self):
        records = {k: {"sass_key": "A" if k.endswith("3") else None} for k in VARIANTS}
        history = []

        def launch(key):
            history.append(key)
            return b"data", 2 if key == BASE else 1

        measure(records, launch, b"data", 6)
        self.assertEqual(history.count("cutlass_O3"), 3)
        self.assertEqual(records["cutlass_O3"]["timed_as"], BASE)
        self.assertEqual(history[12::3], [BASE, "plain_O2", "cutlass_O2"] * 2)
        self.assertEqual(records["plain_O2"]["median_paired_speedup"], 2)

    def test_one_bit_fails_in_alias_or_timing(self):
        for failure in (4, 14):
            calls = iter(range(1, 21))
            records = {k: {"sass_key": "same"} for k in VARIANTS}
            with self.assertRaisesRegex(ValueError, "mismatch"):
                measure(records, lambda _: (bytes([int(next(calls) == failure)]), 1),
                        b"\x00", 4)

    def test_ungapped_abi_and_kernels(self):
        self.assertEqual(C.sizeof(Ungapped), 112)
        self.assertEqual(Ungapped.scores.offset, 96)
        for k in (2, 4, 6, 8, 12, 16):
            fixture = mmseqs(k)
            self.assertEqual(fixture.expected.shape, (4, 8195))
            self.assertTrue(np.all(fixture.expected[0] == 250))
            arg, = fixture.params(*range(1, 10))
            self.assertEqual((arg.nt, arg.first_tile, arg.last_tile, arg.scores),
                             (8195, 1, 1, 9))

    def test_diagonal_reset_padding_and_cap(self):
        t = np.array([[0, 0, 1, 21], [1, 1, 1, 21]], dtype=np.uint8)
        p = np.full((1, 21, 3), -4, dtype=np.int8)
        p[0, 0] = [2, 2, -2]
        p[0, 1] = [-4, -4, 3]
        np.testing.assert_array_equal(ungapped_reference(t, p, np.array([6])), [[6, 3]])

    def test_pair_order_and_gaps(self):
        rows = np.array([[[0, 1], [1, 23], [24, 1]]], dtype=np.uint8)
        np.testing.assert_array_equal(pair_reference(rows, np.arange(576).reshape(24, 24)),
                                      [[[1, 1], [25, 1], [0, 0]]])


if __name__ == "__main__":
    unittest.main()
