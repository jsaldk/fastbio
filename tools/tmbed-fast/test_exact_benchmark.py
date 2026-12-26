"""Audit the benchmark with controlled TSV and cache events, without model weights."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).with_name("bench_exact_cache.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.fasta = self.root / "panel.fa"
        self.fasta.write_text(">a description\nXXX\n>b\nYYY\n")
        self.argv = ["bench", "--scratch", str(self.root), "--unizyme-python", "/other/venv/python"]
        for runner, _, _ in bench.TOOLS.values():
            self.argv.extend(["--command", json.dumps([runner, "--fasta", str(self.fasta)])])
        self.rows = {"tmbed": "a\tSoluble\t0\t0\t\nb\tSoluble\t0\t0\t\n",
                     "light": "a\tNucleus\t0.5\t0.0\nb\tNucleus\t0.5\t0.0\n",
                     "unizyme": "a\t6\t20\t30\t0.4\t95\nb\t6\t20\t30\t0.4\t95\n"}
        self.states = {"tmbed-cold": "miss", "unizyme-cross_tool": "miss"}
        self.drift = False

    def fake_run(self, argv, **kwargs):
        out = Path(argv[argv.index("--out") + 1])
        tool, phase = out.stem.split("-")
        self.assertEqual(argv[0], "/other/venv/python" if tool == "unizyme" else sys.executable)
        header = bench.TOOLS[tool][1].replace(" ", "\t")
        body = self.rows[tool]
        if self.drift and phase == "self_replay":
            body = body.replace("0.5", "0.6")
        out.write_text(header + "\n" + body)
        if phase == "reference":
            stderr = "prott5: native catapro-fast (cuda)"
        else:
            stderr = "prott5: exact " + self.states.get(out.stem, "hit") + " n=2"
        return subprocess.CompletedProcess(argv, 0, stderr=stderr)

    def invoke(self):
        stdout = io.StringIO()
        with patch.object(sys, "argv", self.argv), patch.object(bench.subprocess, "run", self.fake_run), \
                contextlib.redirect_stdout(stdout):
            rc = bench.main()
        return rc, [json.loads(line) for line in stdout.getvalue().splitlines()]

    def test_require_cold_then_cross_tool_then_self(self):
        rc, rows = self.invoke()
        self.assertEqual(rc, 0)
        self.assertEqual([(x["tool"], x["phase"], x["cache"]) for x in rows if x["cache"] != "off"],
                         [("tmbed", "cold", "miss"), ("tmbed", "self_replay", "hit"),
                          ("light", "cross_tool", "hit"), ("light", "self_replay", "hit"),
                          ("unizyme", "cross_tool", "miss"), ("unizyme", "self_replay", "hit")])
        for label, bad in [("tmbed-cold", "hit"), ("light-cross_tool", "miss"),
                           ("unizyme-self_replay", "miss")]:
            with patch.dict(self.states, {label: bad}):
                self.assertEqual(self.invoke()[0], 1)
        self.drift = True
        self.assertEqual(self.invoke()[0], 1)

    def test_reject_same_omissions_reordering_and_duplicates(self):
        for tool, body in self.rows.items():
            first, last = body.splitlines(keepends=True)
            for bad in [first, last + first, last + last, body + first]:
                with patch.dict(self.rows, {tool: bad}), self.assertRaises(ValueError):
                    self.invoke()

    def test_require_finite_numbers_in_all_fields(self):
        for tool, (_, _, numeric) in bench.TOOLS.items():
            for col in numeric:
                first, last = self.rows[tool].splitlines()
                row = first.split("\t")
                row[col] = "nan" if col % 2 else "inf"
                with patch.dict(self.rows, {tool: "\t".join(row) + "\n" + last}), self.assertRaises(ValueError):
                    self.invoke()

    def test_exclusions_checked_per_tool(self):
        p = self.root / "exclusions.json"
        self.argv.extend(["--exclusions", str(p)])
        self.rows["unizyme"] = self.rows["unizyme"].splitlines()[0] + "\n"
        p.write_text(json.dumps({"unizyme": {"b": "missing structure"}}))
        rc, rows = self.invoke()
        self.assertEqual(rc, 0)
        self.assertEqual([(x["rows"], x["excluded"]) for x in rows[::3]], [(2, 0), (2, 0), (1, 1)])
        for bad in [{"c": "absent"}, {"b": ""}, {"b": "short", "a": "long"}]:
            p.write_text(json.dumps({"unizyme": bad}))
            with self.assertRaises(ValueError):
                self.invoke()

    def test_duplicate_panel_ids(self):
        self.fasta.write_text(">a\nXXX\n>a\nYYY\n")
        with self.assertRaises(ValueError):
            self.invoke()


if __name__ == "__main__":
    unittest.main()
