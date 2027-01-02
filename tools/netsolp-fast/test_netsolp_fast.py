"""Lightweight unit tests for NetsolpFastTest."""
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


class NetsolpFastTest(unittest.TestCase):
    def test_syntax_valid(self):
        src = (HERE / "netsolp_fast.py").read_text(encoding="utf-8")
        ast.parse(src, filename="netsolp_fast.py")

    def _import_mod(self):
        try:
            return _load("netsolp_fast_ut", HERE / "netsolp_fast.py")
        except ModuleNotFoundError as exc:
            self.skipTest(f"optional runtime dependency missing: {exc}")

    def test_fasta_reader_if_present(self):
        self.mod = self._import_mod()
        with tempfile.TemporaryDirectory() as td:
            fa = Path(td) / "test.fasta"
            fa.write_text(">seq1 desc\nMKVL\nWA\n>seq2\nACDEFG\n")
            sids, seqs = self.mod.read_fasta(fa)
            self.assertEqual(sids, ["seq1 desc", "seq2"])
            self.assertEqual(seqs, ["MKVLWA", "ACDEFG"])

    def test_contract(self):
        self.mod = self._import_mod()
        self._check_contract()

    def _check_contract(self):
        self.assertTrue(callable(self.mod.main))
        src = (HERE / "netsolp_fast.py").read_text(encoding="utf-8")
        self.assertIn("--cpu", src)
        self.assertIn("--threads", src)
        lut = self.mod.build_lut()
        self.assertEqual(int(lut[ord("L")]), 4)
        self.assertEqual(self.mod.make_batches(self.mod.np.array([10, 20, 30]), 64, 8), [(0, 2), (2, 3)])

    def test_lazy_cli_imports(self):
        import subprocess
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('ns_lazy', {str(HERE / 'netsolp_fast.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
