"""Lightweight unit tests for ProteinfertorchFastTest."""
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


class ProteinfertorchFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "proteinfertorch_ec_fast.py").read_text(encoding="utf-8")
        ast.parse(src, filename="proteinfertorch_ec_fast.py")

    def _import_mod(self):
        try:
            return _load("proteinfertorch_ec_fast_ut", HERE / "proteinfertorch_ec_fast.py")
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
        src = (HERE / "proteinfertorch_ec_fast.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        import torch
        m = self.mod.FastProteInfer(num_labels=8, input_channels=20, output_channels=16, num_resnet_blocks=1).eval()
        x = torch.zeros((2, 20, 12), dtype=torch.float32)
        lens = torch.tensor([10, 6], dtype=torch.int64)
        pad = torch.arange(12)[None, :] >= lens[:, None]
        with torch.inference_mode():
            out = m(x, lens, pad.unsqueeze(1))
        self.assertEqual(tuple(out.shape), (2, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_lazy_cli_imports(self):
        import subprocess
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('pft_lazy', {str(HERE / 'proteinfertorch_ec_fast.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules and 'safetensors' not in sys.modules"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
