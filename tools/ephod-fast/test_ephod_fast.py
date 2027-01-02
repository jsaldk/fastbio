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

    def test_esm1v_fallback_checkpoint_lookup(self):
        import os
        self.mod = self._import_mod()
        with tempfile.TemporaryDirectory() as td:
            empty_home = Path(td) / "empty_torch"
            fb_home = Path(td) / "shared_cache"
            ckpt = fb_home / "hub" / "checkpoints" / f"{self.mod.ESM1V_NAME}.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"stub")
            old_th = os.environ.get("TORCH_HOME")
            old_fb = os.environ.get("EPHOD_TORCH_HOME_FALLBACKS")
            try:
                os.environ["TORCH_HOME"] = str(empty_home)
                os.environ["EPHOD_TORCH_HOME_FALLBACKS"] = str(fb_home)
                import torch
                torch.hub.set_dir(str(empty_home / "hub"))
                found = self.mod._find_esm1v_checkpoint()
                self.assertEqual(found, ckpt)
            finally:
                if old_th is None:
                    os.environ.pop("TORCH_HOME", None)
                else:
                    os.environ["TORCH_HOME"] = old_th
                if old_fb is None:
                    os.environ.pop("EPHOD_TORCH_HOME_FALLBACKS", None)
                else:
                    os.environ["EPHOD_TORCH_HOME_FALLBACKS"] = old_fb

    def test_lazy_cli_imports(self):
        import subprocess
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('ep_lazy', {str(HERE / 'ephod_fast.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
