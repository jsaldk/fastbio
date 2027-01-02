"""Lightweight unit tests for MonoyieldFastTest."""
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


class MonoyieldFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "monoyield_fast.py").read_text(encoding="utf-8")
        ast.parse(src, filename="monoyield_fast.py")

    def _import_mod(self):
        try:
            return _load("monoyield_fast_ut", HERE / "monoyield_fast.py")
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
        src = (HERE / "monoyield_fast.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        import torch
        self.assertFalse(self.mod._can_use_flash_attn(torch.device("cpu"), torch.float32))
        ids, pad_id, special = self.mod._tokenize_esmc_fast(["ACDE"], 16, "biohub/ESMC-6B", None)
        self.assertEqual(len(ids), 1)
        self.assertEqual(int(ids[0][0]), 0)
        self.assertEqual(int(ids[0][-1]), 2)
        self.assertEqual(pad_id, 1)
        self.assertIn(0, special)

    def test_lazy_cli_imports(self):
        import subprocess
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('my_lazy', {str(HERE / 'monoyield_fast.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
