"""Lightweight unit tests for UnizymeFastTest."""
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


class UnizymeFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "unizyme_run.py").read_text(encoding="utf-8")
        ast.parse(src, filename="unizyme_run.py")

    def _import_mod(self):
        try:
            return _load("unizyme_run_ut", HERE / "unizyme_run.py")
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
        src = (HERE / "unizyme_run.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        import inspect
        self.assertIn("use_gpu", inspect.signature(self.mod.run_unizyme).parameters)
        self.assertIn("threads", inspect.signature(self.mod.run_unizyme).parameters)
        keep, skipped = self.mod.usable([("a", "A" * 40), ("b", "A" * 10), ("c", "A" * 35 + "X")], 800)
        self.assertEqual([k for k, _ in keep], ["a"])
        self.assertEqual(len(skipped), 2)


if __name__ == "__main__":
    unittest.main()
