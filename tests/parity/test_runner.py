"""Exercise the public entry point in a temporary checkout without compilers."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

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
        self.assertIn("needs --stock-dir", self.cli_run("--input", self.input, code=2))
        self.assertIn("seqkit.lengths", self.cli_run("--list"))

    def test_missing_and_modified_fixtures(self):
        path = self.data / "fasta/game-1.fa"
        path.write_bytes(b">different\nA\n")
        self.assertIn("fixture changed", self.cli_run(code=2))
        path.unlink()
        self.assertIn("fixture list", self.cli_run(code=2))


if __name__ == "__main__":
    unittest.main()
