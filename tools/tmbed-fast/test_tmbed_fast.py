"""Lightweight unit tests for TmbedFastTest."""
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


class TmbedFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "tmbed_run.py").read_text(encoding="utf-8")
        ast.parse(src, filename="tmbed_run.py")

    def _import_mod(self):
        try:
            return _load("tmbed_run_ut", HERE / "tmbed_run.py")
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
        self.assertEqual(self.mod.encoder_input("ACBJOUZ"), "ACXXXXX")
        src = (HERE / "tmbed_run.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        import inspect
        import torch
        self.assertIn("use_gpu", inspect.signature(self.mod.embed_all).parameters)
        self.assertIn("threads", inspect.signature(self.mod.embed_all).parameters)
        self.assertIn("use_gpu", inspect.signature(self.mod.predict).parameters)
        self.assertIn("threads", inspect.signature(self.mod.predict).parameters)
        enc = self.mod.TableEncoder({"ACDE": torch.ones((4, self.mod.EMBEDDING_DIM), dtype=torch.float16)}, use_gpu=False)
        self.assertEqual(enc.device().type, "cpu")
        out = enc.embed(["ACDE"])
        self.assertEqual(tuple(out.shape), (1, 5, self.mod.EMBEDDING_DIM))
        self.assertEqual(out.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
