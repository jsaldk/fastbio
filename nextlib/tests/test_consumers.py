"""Differential checks with the optional FastBio nextlib package on PYTHONPATH."""
import ast
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    from nextlib import fasta
except ModuleNotFoundError as e:
    if e.name != "nextlib":
        raise
    fasta = None

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = [
    ("tools/canya-fast/canya_run.py", "read_fasta"),
    ("tools/catpred-fast/catpred_fast.py", "read_fasta"),
    ("tools/light-attention-fast/localisation_run.py", "read_fasta"),
    ("tools/light-attention-fast/tmbed_run.py", "read_fasta"),
    ("tools/monoyield-fast/monoyield_fast.py", "read_fasta"),
    ("tools/netsolp-fast/netsolp_fast.py", "read_fasta"),
    ("tools/seq2topt-fast/seq2topt_run.py", "read_fasta"),
    ("tools/tmbed-fast/tmbed_run.py", "read_fasta"),
    ("tools/unizyme-fast/tmbed_run.py", "read_fasta"),
    ("tools/unizyme-fast/unizyme_run.py", "read_fasta"),
]


def load_reader(path, name):
    # Test the runner's actual reader without importing optional ML frameworks.
    module = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name)
    imports = [n for n in module.body if
               (isinstance(n, ast.Import) and all(t.name == "os" for t in n.names)) or
               (isinstance(n, ast.ImportFrom) and n.module == "pathlib")]
    constants = [n for n in module.body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "MAX_LEN"]
    scope = {}
    exec(compile(ast.Module(imports + constants + [function], []), str(path), "exec"), scope)
    return scope[name]


def observe(reader, path, enabled):
    with patch.dict(os.environ):
        if enabled is None:
            os.environ.pop("NEXTLIB_FASTA", None)
        else:
            os.environ["NEXTLIB_FASTA"] = str(int(enabled))
        try:
            result = reader(path)
            if hasattr(result, "__next__"):
                result = list(result)
            return "ok", result
        except (ValueError, IndexError) as error:
            return type(error), str(error)


class ReaderSelection(unittest.TestCase):
    def test_missing_package(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop("NEXTLIB_FASTA", None)
            path = Path(tmp) / "sample.fa"
            path.write_text(">a\nAC\n")
            for script, name in ADAPTERS:
                reader = load_reader(ROOT / script, name)
                expected = observe(reader, path, False)
                with self.subTest(script=script, name=name), patch.dict(
                        sys.modules, {"nextlib": None, "nextlib.fasta": None}):
                    self.assertEqual(expected, observe(reader, path, None))
                    with self.assertRaises(ImportError):
                        observe(reader, path, True)


@unittest.skipIf(fasta is None, "optional nextlib package unavailable")
class FastaParity(unittest.TestCase):
    def test_auto_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.fa"
            path.write_text(">a\nAC\n")
            for script, name in ADAPTERS:
                reader = load_reader(ROOT / script, name)
                target = "records"
                with self.subTest(script=script, name=name), patch.object(
                        fasta, target, wraps=getattr(fasta, target)) as call:
                    expected = observe(reader, path, False)
                    call.assert_not_called()
                    self.assertEqual(expected, observe(reader, path, None))
                    self.assertEqual(call.call_count, int(fasta.BACKEND == "native"))
                    call.reset_mock()
                    self.assertEqual(expected, observe(reader, path, True))
                    call.assert_called_once()

    def test_existing_contract(self):
        fixtures = (
            ">one description\r\nAc\r\nDE\r\n>two\nFG",
            ">one\nac\n>one\nDE\n", ">empty\n>two\nA", "",
            ">  a name\n a*c.\n  >b\n cD\n", ">  \na\n", "prefix\n>one\na",
            ">first µ\n" + "Ac" * 34000 + "\n>last\nXY",
            ">contig_2 # 1 # 30 # -1 # ID=2;partial=01\nac*\n",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for script, name in ADAPTERS:
                reader = load_reader(ROOT / script, name)
                for i, contents in enumerate(fixtures):
                    with self.subTest(script=script, name=name, fixture=i):
                        path = Path(tmp) / "example.fa"
                        path.write_bytes(contents.encode())
                        expected = observe(reader, path, False)
                        if i == 0:
                            self.assertEqual(expected[0], "ok")
                        self.assertEqual(expected, observe(reader, path, True))
                        self.assertEqual(expected, observe(reader, path, None))


if __name__ == "__main__":
    unittest.main()
