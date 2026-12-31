"""Lightweight unit tests for LightAttentionFastTest."""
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


class LightAttentionFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "localisation_run.py").read_text(encoding="utf-8")
        ast.parse(src, filename="localisation_run.py")

    def _import_mod(self):
        try:
            return _load("localisation_run_ut", HERE / "localisation_run.py")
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
        src = (HERE / "localisation_run.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        import torch
        m = self.mod.LightAttention(embeddings_dim=16, output_dim=10, kernel_size=3).eval()
        x = torch.zeros((2, 16, 8), dtype=torch.float32)
        mask = torch.ones((2, 8), dtype=torch.bool)
        with torch.inference_mode():
            out = m(x, mask)
        self.assertEqual(tuple(out.shape), (2, 10))
        self.assertTrue(torch.isfinite(out).all())

    def test_lazy_cli_imports(self):
        import subprocess
        code = (
            f"import importlib.util, sys; sys.path.insert(0, {str(HERE)!r}); "
            f"spec = importlib.util.spec_from_file_location('la_lazy', {str(HERE / 'localisation_run.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
