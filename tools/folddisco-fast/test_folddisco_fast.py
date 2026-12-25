"""Contract tests with a local stand-in. No database or network required."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).with_name("folddisco_fast.py").absolute()

# Only the command-line contract is modeled. Treat inputs as opaque labels.
STUB = r'''#!/usr/bin/env python3
from pathlib import Path
import json
import os
import sys

if os.getenv("SLOW"):
    import time
    time.sleep(2)

args = sys.argv[1:]
assert args[0] == "query"
def val(flag):
    return args[args.index(flag) + 1]

if "-p" in args:
    rows = [(val("-p"), val("-q"), val("-o"))]
else:
    rows = [line.split("\t") for line in Path(val("-q")).read_text().splitlines()]
with open("calls", "a") as log:
    print(json.dumps([len(rows), int(val("-t")), val("-i")]), file=log)
if os.getenv("EXTRA_DUP"):
    (Path(rows[0][2]).parent / "two").write_bytes(b"unexpected")
if os.getenv("NEW_DIR"):
    Path("result").mkdir()
if os.getenv("FAIL_LATE") and len(Path("calls").read_text().splitlines()) > 1:
    raise SystemExit(4)
for i, (src, token, dest) in enumerate(rows):
    if os.getenv("FAIL") and i:
        raise SystemExit(4)
    if os.getenv("DROP") and i:
        continue
    text = src + "|" + token + ("|header" if "--header" in args else "")
    if os.getenv("DRIFT") and "-p" not in args:
        text += "|drift"
    Path(dest).write_bytes(text.encode() if token != "zero" else b"")
'''


class OfflineBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.root / "stub"
        self.binary.write_text(STUB)
        self.binary.chmod(0o700)
        self.manifest = self.root / "manifest.tsv"
        self.manifest.write_text("a file\tfirst\tone\na file\tfirst\ttwo\na file\tsecond\tthree\nb\tfirst\tfour\nb\tzero\tfive\n")
        for name in ("a file", "b"):
            (self.root / name).touch()

    def invoke(self, *args, **changes):
        return subprocess.run([sys.executable, str(TOOL), "--binary", str(self.binary),
                               "--index", "index prefix", "--manifest", self.manifest.name,
                               "--threads", "64", "--header", *args],
                              cwd=self.root, capture_output=True, text=True,
                              env={**os.environ, "SLURM_CPUS_PER_TASK": "6", **changes})

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls").read_text().splitlines()]

    def test_exact_duplicates_only_and_independent_files(self):
        result = self.invoke("--out-dir", "result")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["unique"], 4)
        self.assertEqual(len(self.calls()), 1)
        count, workers, index = self.calls()[0]
        self.assertEqual((count, index), (4, "index prefix"))
        self.assertTrue(1 <= workers <= 4)
        out = self.root / "result"
        self.assertEqual((out / "one").read_bytes(), (out / "two").read_bytes())
        (out / "one").write_text("edited")
        self.assertEqual((out / "two").read_bytes(), b"a file|first|header")
        self.assertEqual((out / "three").read_bytes(), b"a file|second|header")
        self.assertEqual((out / "four").read_bytes(), b"b|first|header")
        self.assertEqual((out / "five").read_bytes(), b"")
        self.assertNotEqual(self.invoke("--out-dir", "result").returncode, 0)
        self.assertEqual((out / "one").read_text(), "edited")

    def test_benchmark_controls_and_rotation(self):
        result = self.invoke("--benchmark", "3", "--scratch", ".")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["matched_files"], 5)
        self.assertEqual(set(report["seconds"]), {"single", "native", "coalesced"})
        self.assertTrue(all(len(v) == 3 for v in report["seconds"].values()))
        a, b, c = [1] * 5, [5], [4]
        self.assertEqual([n for n, _, _ in self.calls()], a + b + c + b + c + a + c + a + b)

    def test_drift_rejected(self):
        result = self.invoke("--benchmark", "1", DRIFT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("byte parity failed", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_no_partial_output(self):
        for fault in ("DROP", "FAIL"):
            with self.subTest(fault=fault):
                result = self.invoke("--out-dir", "result", **{fault: "1"})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / "result").exists())
                self.assertEqual(result.stdout, "")

    def test_duplicate_destination_cannot_hide_unrequested_native_output(self):
        result = self.invoke("--out-dir", "result", EXTRA_DUP="1")
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "result").exists())
        self.assertEqual(result.stdout, "")

    def test_new_destination_during_processing_is_preserved(self):
        result = self.invoke("--out-dir", "result", NEW_DIR="1")
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list((self.root / "result").iterdir()), [])
        self.assertEqual(result.stdout, "")

    def test_chunking_keeps_global_order_and_reuses_distant_duplicate(self):
        self.manifest.write_text("b\tzero\ta\nb\t1\tb\nb\t2\tc\nb\t3\td\n"
                                 "b\t4\te\nb\t1\tf\nb\tzero\tg\n")
        result = self.invoke("--batch-size", "2", "--out-dir", "result")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual((summary["submitted"], summary["launches"]), (5, 3))
        self.assertEqual([n for n, _, _ in self.calls()], [2, 2, 1])
        out = self.root / "result"
        self.assertEqual((out / "f").read_bytes(), b"b|1|header")
        self.assertEqual((out / "g").read_bytes(), b"")

    def test_chunked_benchmark_preserves_native_control(self):
        result = self.invoke("--batch-size", "2", "--benchmark", "1")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["submitted_per_round"],
                         {"single": 5, "native": 5, "coalesced": 4})
        self.assertEqual(summary["launches_per_round"],
                         {"single": 5, "native": 3, "coalesced": 2})
        self.assertEqual([n for n, _, _ in self.calls()], [1]*5 + [2, 2, 1] + [2, 2])

    def test_late_failure_never_publishes_earlier_chunks(self):
        result = self.invoke("--batch-size", "2", "--out-dir", "result", FAIL_LATE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 2)
        self.assertFalse((self.root / "result").exists())
        self.assertEqual(result.stdout, "")

    def test_timeout_removes_staging(self):
        before = set(self.root.iterdir())
        for action in (("--out-dir", "result"), ("--benchmark", "1", "--scratch", ".")):
            with self.subTest(action=action):
                result = self.invoke("--timeout", "0.1", *action, SLOW="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("timed out", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(set(self.root.iterdir()), before)

    def test_invalid_limits_before_launch(self):
        for arg, value in (("--threads", "-1"), ("--batch-size", "-1"),
                           ("--timeout", "0"), ("--timeout", "nan"), ("--timeout", "inf")):
            with self.subTest(arg=arg, value=value):
                result = self.invoke(arg, value, "--out-dir", "result")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / "calls").exists())

    def test_invalid_manifest_rejected_before_launch(self):
        for bad in ("", "b\ttoken\n", "b\ttoken\t../escape\n", "b\ttoken\t/a\n",
                    "b\ttoken\tsame\nb\tother\tsame\n", "missing\ttoken\tresult\n",
                    "b\tfoo.tsv\tresult\n", "b\t\tresult\n"):
            with self.subTest(manifest=bad):
                self.manifest.write_text(bad)
                self.assertNotEqual(self.invoke("--out-dir", "result").returncode, 0)
                self.assertFalse((self.root / "calls").exists())


if __name__ == "__main__":
    unittest.main()
