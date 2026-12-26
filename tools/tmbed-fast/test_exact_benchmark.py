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
        self.alter = {}
        self.hashes = {}

    def fake_run(self, argv, **kwargs):
        out = Path(argv[argv.index("--out") + 1])
        tool, phase = out.stem.split("-")
        self.assertEqual(argv[0], "/other/venv/python" if tool == "unizyme" else sys.executable)
        header = bench.TOOLS[tool][1].replace(" ", "\t")
        body = self.rows[tool]
        if self.drift and phase == "self_replay":
            body = body.replace("0.5", "0.6")
        out.write_text(header + "\n" + self.alter.get(out.stem, body))
        self.assertEqual(kwargs["env"]["ENZO_PROTT5_AUDIT"], "1")
        self.assertEqual(kwargs["umask"], 0o077)
        if phase in bench.UNCACHED:
            self.assertNotIn("ENZO_PROTT5_CACHE_DIR", kwargs["env"])
            stderr = "prott5: native catapro-fast (cuda)"
        else:
            stderr = "prott5: exact " + self.states.get(out.stem, "hit") + " n=2"
        if self.hashes:
            a, b, c = self.hashes.get(out.stem, "abc")
            stderr += f"\nprott5: audit inputs={a * 64} unordered={b * 64} embeddings={c * 64}"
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
        self.assertEqual([(x["rows"], x["excluded"]) for x in rows[::4]], [(2, 0), (2, 0), (1, 1)])
        for bad in [{"c": "absent"}, {"b": ""}, {"b": "short", "a": "long"}]:
            p.write_text(json.dumps({"unizyme": bad}))
            with self.assertRaises(ValueError):
                self.invoke()

    def test_uncached_instability_and_cached_disagreement(self):
        self.alter["light-uncached_repeat"] = self.rows["light"].replace("0.5", "0.51")
        rc, rows = self.invoke()
        self.assertEqual(rc, 1)
        repeated = rows[5]
        self.assertEqual(repeated["phase"], "uncached_repeat")
        self.assertEqual(repeated["vs_reference"]["numeric_changes"], 2)
        self.assertGreater(repeated["vs_reference"]["max_abs"]["location_probability"], 0)
        self.assertTrue(rows[7]["cached_repeat_equal"])
        self.assertTrue(rows[7]["byte_equal"])
        self.alter.clear()
        self.alter["light-self_replay"] = self.rows["light"].replace("Nucleus", "Other").replace("0.0", "-0.0")
        rc, rows = self.invoke()
        self.assertEqual(rc, 1)
        delta = rows[7]["vs_first_cached"]
        self.assertFalse(rows[7]["cached_repeat_equal"])
        self.assertEqual((delta["label_changes"], delta["signed_zero_changes"]), (2, 2))

    def test_optional_embedding_diagnostics(self):
        self.hashes = {"unizyme-" + x: "dbc" for x in
                       ("reference", "uncached_repeat", "cross_tool", "self_replay")}
        rc, rows = self.invoke()
        self.assertEqual(rc, 0)
        self.assertEqual(rows[10]["vs_tmbed_audit"], {"inputs": False, "unordered": True, "embeddings": True})
        self.hashes["light-cross_tool"] = "abd"
        rc, rows = self.invoke()
        self.assertEqual(rc, 1)
        self.assertFalse(rows[6]["audit_equal"]["embeddings"])
        self.assertTrue(rows[6]["byte_equal"])
        with self.assertRaises(RuntimeError):
            bench.audit_event("prott5: audit inputs=garbage")

    def test_private_artifacts_survive_invalid_ids(self):
        private = self.root / "private"
        self.argv += ["--private-dir", str(private)]
        self.alter["light-cross_tool"] = "b\tNucleus\t0.5\t0.0\na\tNucleus\t0.5\t0.0\n"
        with self.assertRaisesRegex(ValueError, '"ordered_ids_equal": false'):
            self.invoke()
        self.assertEqual(private.stat().st_mode & 0o777, 0o700)
        self.assertTrue((private / "light-cross_tool.tsv").is_file())
        self.assertTrue((private / "light-cross_tool.stderr").is_file())
        for path in private.iterdir():
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_duplicate_panel_ids(self):
        self.fasta.write_text(">a\nXXX\n>a\nYYY\n")
        with self.assertRaises(ValueError):
            self.invoke()


if __name__ == "__main__":
    unittest.main()
