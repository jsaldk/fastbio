"""CPU-only checks for the non-MMA matrix. No GPU or compiler required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pragma_controls import (ARMS, DIRECTIVE, LEVELS, assemble, code_hash, comparisons,
                             eligible, supported, variants)
from sweep import measure

SOURCE = """.version 9.3
.target sm_90
.visible .entry mmsf_ungapped_k2(.param .align 8 .b8 args[112])
.maxntid 256, 1, 1
{ // a comment with }
  { mov.u32 %r1, 1; }
  ret;
}
.visible .entry mmsf_ungapped_k4() { ret; }
"""


class Controls(unittest.TestCase):
    def test_isolate_one_entry_and_preserve_every_other_byte(self):
        for name, symbol in (("mmsf_ungapped_k2", "mmsf_ungapped_k2"),
                             ("_Z11score_pairsPi", "score_pairs")):
            src = SOURCE.replace("mmsf_ungapped_k2", name)
            cells = variants(src, symbol, "90")
            self.assertEqual(tuple(cells), ARMS)
            for key, (entry, code) in cells.items():
                tagged = key in ("cutlass", "both")
                hint = key in ("pragma", "both")
                self.assertEqual(entry, ("cutlass_" if tagged else "") + name)
                self.assertEqual(code.count(DIRECTIVE), int(hint))
                self.assertEqual(code.replace("\n\t" + DIRECTIVE + "\n", "").replace(entry, name), src)
                if hint:
                    self.assertLess(code.index(DIRECTIVE), code.index("mov.u32"))

    def test_reject_wrong_input(self):
        for source in (SOURCE.replace("9.3", "9.2"), SOURCE.replace("sm_90", "sm_89"),
                       SOURCE + DIRECTIVE, SOURCE.replace("mov.u32", "mma.sync"),
                       SOURCE.replace("k4", "k2")):
            with self.assertRaises(ValueError):
                variants(source, "mmsf_ungapped_k2", "90")

    def test_exclusion_versions_and_ignored_diagnostics(self):
        self.assertFalse(eligible("node", {"SLURM_JOB_PARTITION": "PuMa"}))
        self.assertFalse(eligible("puma01", {}))
        self.assertTrue(supported("Cuda compilation tools, release 13.3, V13.3"))
        self.assertFalse(supported("ptxas release 13.2"))
        with tempfile.TemporaryDirectory() as root, patch("subprocess.run") as run:
            log = Path(root) / "build.log"
            run.return_value.returncode = 0
            for message in ("Ignoring pragma", "unknown pragma", "mma_throughput ignored"):
                run.return_value.stdout = message
                with self.assertRaises(ValueError):
                    assemble(["ptxas"], log)
                self.assertEqual(log.read_text(), message)

    def test_machine_code_and_all_pairings(self):
        a = ("Function : abc\n/*0000*/ MOV; /* 0x0123456789abcdef */\n"
             "/* 0x0000000000000001 */")
        b = a.replace("Function : abc\n", "Function : cutlass_abc\n", 1)
        self.assertEqual(code_hash(a, "abc"), code_hash(b, "cutlass_abc"))
        self.assertNotEqual(code_hash(a, "abc"), code_hash(a.replace("01 */", "02 */"), "abc"))
        with self.assertRaises(ValueError):
            code_hash(a.replace("MOV", "HMMA.16816"), "abc")
        builds = {f"{arm}_O{level}": dict(code_sha256=(arm == "cutlass" and level == 3),
                                         sass_key=None) for level in LEVELS for arm in ARMS}
        pairs = comparisons(builds)
        self.assertEqual(len(pairs["O2"]), 6)
        self.assertEqual(pairs["O2"]["cutlass_vs_pragma"], "same")
        self.assertEqual(pairs["O3"]["cutlass_vs_pragma"], "different")
        history = []
        def launch(key):
            history.append(key)
            return b"x", 1.0
        measure(builds, launch, b"x", 8)
        self.assertTrue(all(history.count(key) == 11 for key in builds))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            measure(builds, lambda key: (b"y" if key == "both_O2" else b"x", 1.0), b"x", 8)


if __name__ == "__main__":
    unittest.main()
