"""Offline regression tests for the standalone release comparison."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_standalone.py"


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.release = self.root / "example-fast"
        self.candidate = self.root / "standalone"
        self.shim = self.root / "shim.so"
        self.shim.write_bytes(b"fake")

    def invoke(self, cases, original, candidate=None, *options, status=0):
        for path, body in [(self.release, original),
                           (self.candidate, original if candidate is None else candidate)]:
            path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
            path.chmod(0o755)
        suite = self.root / "cases.json"
        suite.write_text(json.dumps(cases))
        process = subprocess.run([sys.executable, SCRIPT, self.release, self.candidate, suite,
                                  "--repeat", "2", "--sidecar", self.shim, *options],
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, status, process.stdout + process.stderr)
        if status != 2:
            return json.loads(process.stdout)

    def test_isolation_sizes_and_alternation(self):
        log = self.root / "order"
        body = f"""test "${{CUDA_VISIBLE_DEVICES}}" = ""
test ! -e out
cat "$1" - >out
echo "${{0##*/}}"
if test -f "$(dirname "$0")/shim.so"; then echo A; else echo B; fi >>'{log}'"""
        result = self.invoke([dict(name="io", args=["dir/file 1"], files={"dir/file 1": ""},
                                   stdin="x" * 200000)], body, None, "--sidecar", str(self.shim))
        self.assertTrue(result["pass"])
        self.assertEqual(result["release_total_bytes"], self.release.stat().st_size + 4)
        self.assertEqual(result["standalone"]["bytes"], self.candidate.stat().st_size)
        self.assertEqual(log.read_text().split(), ["A", "B", "B", "A"])
        self.assertIn("out", result["cases"][0]["reference"]["files"])
        self.assertGreater(result["cases"][0]["speedup"], 0)

    def test_mismatch_and_error_are_not_wins(self):
        for body in ["echo bad", "echo bad >&2", "echo bad >output", "exit 4", "kill -TERM $$"]:
            with self.subTest(body=body):
                result = self.invoke([dict(name="negative", args=[])], "true", body, status=1)
                self.assertFalse(result["pass"])
                self.assertNotIn("speedup", result["cases"][0])

    def test_expected_error(self):
        result = self.invoke([dict(name="bad", args=["--bad"], exit=2)], "echo invalid >&2; exit 2")
        self.assertTrue(result["pass"])
        self.assertNotIn("speedup", result["cases"][0])

    def test_gpu_requires_evidence_on_both(self):
        gpu = dict(name="gpu", args=[], mode="gpu", gpu_marker="kernel completed")
        yes, no = "echo 'kernel completed' >&2", "echo 'no kernel completed' >&2"
        for a, b in [(no, yes), (yes, no)]:
            result = self.invoke([gpu], a, b, status=1)
            self.assertIn("no GPU execution evidence", result["cases"][0]["error"])
        self.assertTrue(self.invoke([gpu], yes)["pass"])
        del gpu["gpu_marker"]
        self.invoke([gpu], yes, status=2)

    def test_timeout_and_bad_fixtures(self):
        case = dict(name="timeout", args=[])
        result = self.invoke([case], "sleep 30 & wait", None, "--timeout", "0.1", status=1)
        self.assertIn("timeout", result["cases"][0]["error"])
        self.invoke([], "true", status=2)
        self.invoke([case, case], "true", status=2)
        self.invoke([dict(case, files={"../bad": "x"})], "true", status=2)


if __name__ == "__main__":
    unittest.main()
