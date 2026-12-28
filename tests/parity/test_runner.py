"""Exercise the public entry point in a temporary checkout without compilers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


class ParityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "checkout with spaces"
        self.data = self.root / "tests/parity"
        shutil.copytree(HERE, self.data)
        self.cli = self.root / "parity"
        shutil.copy2(HERE.parents[1] / "parity", self.cli)
        self.fast = self.root / "dist/bin/seqtk-fast"
        self.stock = self.root / "original/seqtk"
        self.input = self.root / "own input.fa"
        self.input.write_bytes(b">id\nacgt\n")

    @staticmethod
    def script(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def cli_run(self, *args, code=0):
        r = subprocess.run([self.cli, *args], cwd=self.root.parent, capture_output=True, text=True)
        self.assertEqual(r.returncode, code, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def live(self, code=0):
        return self.cli_run("seqtk.clean", "--input", self.input,
                            "--stock-dir", self.stock.parent, code=code)

    def test_selectors_deduplicate_and_check_all_bytes(self):
        # Independent ID/sequence projection for the seven bundled inputs.
        self.script(self.fast, r"""awk '/^>/ {if(NR>1) print ""; print $1; next}
            {printf "%s",$0} END {print ""}' "$5" """)
        output = self.cli_run("seqtk.clean", "seqtk.clean", "--json")
        result = json.loads(output)
        self.assertEqual((result["passed"], result["total"]), (7, 7))
        self.assertEqual(result["matched_bytes"], 14694)
        self.assertIn("saved seqtk", result["checks"][0]["reference"])

    def test_multi_tool_and_single_bad_byte(self):
        self.script(self.fast, "printf 'x'")
        self.script(self.fast.with_name("ufasta-fast"), "exit 4")
        text = self.cli_run("seqtk.clean", "ufasta", code=1)
        self.assertIn("byte 1 differs", text)
        self.assertIn("exited 4", text)
        self.assertIn("0/21 byte-identical", text)

    def test_live_and_truncated_final_newline(self):
        self.script(self.stock, 'cat "$5"')
        self.script(self.fast, 'exec cat "$5"')
        self.assertIn("1/1 byte-identical", self.live())
        self.script(self.fast, "printf '>id\\nacgt'")
        self.assertIn("byte 9 differs (hex): expected 0a, got EOF", self.live(1))

    def test_empty_and_failed_process_are_not_matches(self):
        self.script(self.stock, "true")
        self.script(self.fast, "exit 0")
        self.assertIn("both outputs empty", self.live(1))
        self.script(self.stock, "exit 13")
        self.assertIn("exited 13", self.live(1))

    def test_no_self_comparisons(self):
        self.script(self.fast, 'cat "$5"')
        self.stock.parent.mkdir()
        self.stock.symlink_to(self.fast)
        self.assertIn("refusing FastBio alias", self.live(1))
        self.stock.unlink()
        shutil.copy2(self.fast, self.stock)
        self.assertIn("same executable", self.live(1))
        self.script(self.stock, 'exec seqtk-fast "$@"')
        self.assertIn("refusing FastBio alias", self.live(1))

    def test_missing_and_invalid_selections_fail(self):
        self.assertIn("missing executable", self.cli_run("--bin-dir", self.root, "seqtk", code=1))
        self.assertIn("unknown", self.cli_run("typo", code=2))
        self.assertIn("no FASTA files", self.cli_run("--here", code=2))
        self.assertIn("--rounds needs", self.cli_run("--bench", "--rounds", "3", code=2))
        self.assertIn("--rounds needs", self.cli_run("--rounds", "4", code=2))
        self.assertIn("seqkit.lengths", self.cli_run("--list"))

    def test_here_runs_in_callers_directory_and_times_every_pair(self):
        cwd = self.root.parent
        (cwd / "reads.FASTA").write_bytes(b">A\nACGT\n")
        (cwd / "name with spaces.faa").write_bytes(b">B\nMP\n")
        (cwd / ".hidden.fa").write_bytes(b"x")
        (cwd / "folder.fa").mkdir()
        self.script(self.stock, 'printf S >> order; cat "$5"')
        self.script(self.fast, 'test "$1 $2" = "-@ 1"; printf F >> order; cat "$7"')
        alias = self.fast.with_name("seqtk")
        alias.symlink_to(self.fast)
        path = os.pathsep.join([str(alias.parent), str(self.stock.parent), os.environ["PATH"]])
        with patch.dict(os.environ, PATH=path):
            output = self.cli_run("seqtk.clean", "--here", "--bench", "--json")
        result = json.loads(output)
        self.assertEqual((result["passed"], result["total"]), (2, 2))
        self.assertEqual(result["matched_bytes"], 14)
        self.assertEqual((cwd / "order").read_text(), "SFSFFSSFFS" * 2)
        bench = result["checks"][0]["benchmark"]
        self.assertEqual(len(bench["original_rounds_ms"]), 4)
        self.assertEqual(len(bench["fastbio_rounds_ms"]), 4)
        self.assertEqual(bench["speedup"], bench["original_ms"] / bench["fastbio_ms"])

    def test_no_speed_on_timed_mismatch(self):
        self.script(self.stock, 'cat "$5"')
        self.script(self.fast, 'if test -f ran; then echo oops; else touch ran; cat "$7"; fi')
        text = self.cli_run("seqtk.clean", "--input", self.input, "--bench",
                            "--stock-dir", self.stock.parent, "--json", code=1)
        row = json.loads(text)["checks"][0]
        self.assertNotIn("benchmark", row)
        self.assertEqual(row["passed"], 0)
        self.assertIn("byte 1 differs", str(row["failures"]))

    def test_benchmark_requires_original(self):
        self.script(self.fast, "exit 1")
        with patch.dict(os.environ, PATH=str(self.root)):
            result = subprocess.run([sys.executable, self.cli,
                                     "seqtk", "--bench"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("independent seqtk missing", result.stdout)
        self.assertNotIn("×", result.stdout)

    def test_missing_and_modified_fixtures(self):
        path = self.data / "fasta/game-1.fa"
        path.write_bytes(b">different\nA\n")
        self.assertIn("fixture changed", self.cli_run(code=2))
        path.unlink()
        self.assertIn("fixture list", self.cli_run(code=2))


if __name__ == "__main__":
    unittest.main()
