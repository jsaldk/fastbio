"""Lightweight unit tests for EphodFastTest."""
from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class EphodFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "ephod_fast.py").read_text(encoding="utf-8")
        ast.parse(src, filename="ephod_fast.py")

    def _import_mod(self):
        try:
            return _load("ephod_fast_ut", HERE / "ephod_fast.py")
        except ModuleNotFoundError as exc:
            self.skipTest(f"optional runtime dependency missing: {exc}")

    def test_fasta_reader_if_present(self):
        self.mod = self._import_mod()
        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "test.fasta"
            fa.write_text(">seq1 desc\nmkvl\nwa\n>seq2\nACDEFG\n")
            if hasattr(self.mod, "read_fasta"):
                recs = self.mod.read_fasta(fa)
                self.assertEqual(recs, [("seq1", "MKVLWA"), ("seq2", "ACDEFG")])

    def test_contract(self):
        self.mod = self._import_mod()
        self._check_contract()

    def _check_contract(self):
        self.assertTrue(callable(self.mod.main))
        src = (HERE / "ephod_fast.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "s.fasta"
            fa.write_text(">p1 desc\nacXdef\n>p2\n---\n")
            keys, seqs = self.mod.read_sanitised(fa)
            self.assertEqual(keys, ["p1", "p2"])
            self.assertEqual(seqs, ["ACDEF", "A"])


if __name__ == "__main__":
    unittest.main()
