import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import build
import preflight


class Build(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.q = self.root / "q.fa"
        self.q.write_bytes(b">q\nMLRPV\n")
        self.t = self.root / "t.fa"
        self.t.write_bytes(b">t\nDEPI\n")

    def test_overlap(self):
        build.disjoint(self.q, [self.t])
        for bad in (b">q renamed\nAAAAAAAAAA", b">other\nMl\nRpv", b"raw", b">no_seq\n"):
            self.t.write_bytes(bad)
            with self.assertRaises(ValueError):
                build.disjoint(self.q, [self.t])

    def test_full_inputs(self):
        with self.assertRaisesRegex(ValueError, "575748"):
            preflight.verify(self.t, self.q, self.t, self.t)
        search, linear = self.root / "search", self.root / "linear"
        for path, n in [(self.t, 575748), (search, 1000), (linear, 10000)]:
            path.write_bytes(b">x\nA\n" * n)
        self.assertEqual(preflight.verify(self.t, self.q, search, linear)["linear"]["records"], 10000)

    def test_instrument_then_consume(self):
        for cc in ["gcc", "clang"]:
            for phase in ["control", "generate", "use"]:
                flags = " ".join(build.settings(cc, 4, self.root, phase))
                self.assertIn("-flto=", flags)
                self.assertNotIn("-ffast-math", flags)
                if phase == "generate":
                    self.assertIn("generate", flags)
                    self.assertIn("-fprofile-update=atomic", flags)
                elif phase == "use":
                    self.assertIn("use=", flags)
                    self.assertNotIn("generate", flags)
                else:
                    self.assertNotIn("-fprofile", flags)

    def test_missing_profile_or_empty_output(self):
        prof = self.root / "profiles"
        prof.mkdir()
        for cc in ["gcc", "clang"]:
            with self.assertRaisesRegex(RuntimeError, "empty PGO"), patch.object(build, "run"):
                for mode in build.WORKFLOWS:
                    (self.root / (mode + ".m8")).write_bytes(b"")
                build.train(None, cc, prof, self.root, self.q, self.t, 2, os.environ)
            with self.assertRaisesRegex(RuntimeError, "no .* profiles"), patch.object(build, "run"):
                for mode in build.WORKFLOWS:
                    (self.root / (mode + ".m8")).write_bytes(b"x")
                build.train(None, cc, prof, self.root, self.q, self.t, 2, os.environ)


if __name__ == "__main__":
    unittest.main()
