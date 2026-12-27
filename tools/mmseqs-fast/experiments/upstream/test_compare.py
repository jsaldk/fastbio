"""Run with python3 -B test_compare.py."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare

ROW = b"q\tt\t0.955\t100\t1\t1\t1\t100\t1\t100\t1.00E-02\t80\n"
OTHER = ROW.replace(b"q\tt", b"q\tt2")
CHANGED = ROW.replace(b"0.955", b"0.956")


class Rows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def prepare(self, name, data):
        path = self.root / name
        dest = self.root / (name + ".sorted")
        path.write_bytes(data)
        return dict(file=str(path), sha256=compare.digest(path),
                    rows=compare.sorted_rows(path, dest, chunk_size=1),
                    sorted=dest, sorted_sha256=compare.digest(dest))

    def test_exact_and_order(self):
        ref = self.prepare("a", ROW + OTHER)
        for i, contents in enumerate([ROW + OTHER, OTHER + ROW, (ROW + OTHER).strip(),
                                      (ROW + OTHER).replace(b"\n", b"\r\n")]):
            stats = compare.parity(ref, self.prepare(f"case{i}", contents))
            self.assertTrue(stats["identical_rows"])
            self.assertEqual(stats["identical_bytes"], i == 0)

    def test_changed_rows_and_duplicate_pairs(self):
        ref = self.prepare("r", ROW * 3 + OTHER)
        cur = self.prepare("c", CHANGED + ROW + OTHER * 3)
        stats = compare.parity(ref, cur)
        self.assertFalse(stats["identical_rows"])
        self.assertEqual((stats["matched_rows"], stats["changed_rows"],
                          stats["missing_pairs"], stats["extra_pairs"]), (2, 1, 1, 2))

    def test_empty_candidate(self):
        stats = compare.parity(self.prepare("r", ROW * 2), self.prepare("c", b""))
        self.assertEqual(stats["missing_pairs"], 2)

    def test_malformed_row(self):
        for bad in (b"\n", ROW.replace(b"0.955", b"inf"), ROW.replace(b"q", b"")):
            with self.assertRaises(ValueError):
                self.prepare("bad", bad)

    def test_mirrored_pairs(self):
        initial, a, b, c, d = compare.orders(list("abcd"), 4)
        self.assertEqual(initial, a)
        self.assertEqual(a[::-1], b)
        self.assertEqual(c[::-1], d)
        self.assertNotEqual(a, c)


class Replay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "results"
        self.stub = self.root / "stub"
        self.input = self.root / "data.fa"
        self.input.write_text(">a\nMAAAA\n")
        self.args = ["--queries", str(self.input), "--target", str(self.input),
                     "--out", str(self.out), "--threads", "1", "--rounds", "2",
                     "--workflow", "easy-linsearch"]
        for label in compare.REQUIRED:
            self.args += ["--" + label, str(self.stub)]

    def replay(self, action):
        self.stub.write_text(f"""#!/usr/bin/env python3
from pathlib import Path
import os, sys
assert sys.argv[1] == "easy-linsearch" and sys.argv[-2:] == ["--seed-sub-mat", "blosum62.out"]
name = Path.cwd().name
number = int(Path.cwd().parent.name)
assert os.getenv("FASTBIO_LINSEARCH_STOCK") == ("1" if name == "candidate" else None)
data = {ROW!r}
other = {OTHER!r}
{action}
Path(sys.argv[4]).write_bytes(data)
""")
        self.stub.chmod(0o755)
        with contextlib.redirect_stdout(io.StringIO()), patch.dict(os.environ, {"FASTBIO_LINSEARCH_STOCK": "1"}):
            return compare.main(self.args)

    def test_all_match(self):
        self.args.extend(["--candidate", str(self.stub), "--extra", f"gcc-lto={self.stub}"])
        self.assertEqual(self.replay(""), 0)
        self.assertTrue(json.loads((self.out / "summary.json").read_text())["exact"])
        self.assertEqual(len((self.out / "results.jsonl").read_text().splitlines()), 18)
        with self.assertRaises(FileExistsError):
            self.replay("")

    def test_reference_drift(self):
        self.assertEqual(self.replay("""if name != "gcc" and number == 1: data = other + data
else: data += other"""), 3)
        summary = json.loads((self.out / "summary.json").read_text())["workflows"]["easy-linsearch"]
        self.assertEqual(summary["stock"]["fixed_byte_failures"], [1])
        self.assertEqual(summary["stock"]["fixed_row_failures"], [])
        self.assertEqual(summary["gcc"]["paired_byte_failures"], [1])
        self.assertEqual(summary["gcc"]["fixed_byte_failures"], [])
        self.assertEqual(summary["rust55"]["paired_byte_failures"], [])
        self.assertEqual(summary["rust55"]["fixed_byte_failures"], [1])
        self.assertTrue(all(x["qualified_speedup"] is None for x in summary.values()))

    def test_serial_reference_is_diagnostic(self):
        self.args.extend(["--serial-check", "--threads", "2"])
        self.assertEqual(self.replay("""if number == -1:
    assert os.environ["OMP_NUM_THREADS"] == sys.argv[sys.argv.index("--threads")+1] == "1"
    data = other + data
else:
    data += other"""), 0)
        s = json.loads((self.out / "summary.json").read_text())["workflows"]["easy-linsearch"]
        self.assertEqual(s["gcc"]["serial_byte_failures"], [0, 1, 2])

    def test_bad_reference(self):
        with self.assertRaises(ValueError):
            self.replay('data = b""')
        self.assertFalse((self.out / "summary.json").exists())

    def test_failed_process(self):
        with self.assertRaisesRegex(RuntimeError, "exited 9"):
            self.replay("sys.exit(9)")
        self.assertFalse((self.out / "summary.json").exists())

    def test_reject_unsafe_name(self):
        self.args += ["--extra", "../stock=abc"]
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            compare.parse(self.args)


if __name__ == "__main__":
    unittest.main()
