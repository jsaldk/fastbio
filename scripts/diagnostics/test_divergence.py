"""CLI tests using synthetic, local artifacts only."""

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT = Path(__file__).with_name("divergence.py").resolve()


def hit(i, score=40):
    return f"q{i}\tt{i}\t99.5\t80\t0\t0\t1\t80\t1\t80\t1e-8\t{score}\n"


class DivergenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def stage(self, name, fmt, a, b):
        for suffix, value in [(".a", a), (".b", b)]:
            (self.root / (name + suffix)).write_bytes(
                value.encode() if isinstance(value, str) else value)
        return ["--stage", name, fmt, name + ".a", name + ".b"]

    def compare(self, status, *options):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--tool", "mmseqs-fast", "--out", "report.json", *options],
            cwd=self.root, capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, status, proc.stderr)
        path = self.root / "report.json"
        if status == 2:
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse(path.exists())
            return
        data = json.loads(path.read_text())
        self.assertEqual((data["kind"], data["tool"]), ("divergence", "mmseqs-fast"))
        self.assertEqual(data["summary"]["match"], status == 0)
        return data

    def test_reordered_duplicates_and_empty(self):
        data = self.compare(0, *self.stage("none", "m8", "", ""),
                            *self.stage("out", "m8", hit(1)*2 + hit(2), hit(2) + hit(1)*2))
        self.assertIsNone(data["summary"]["first_divergence"])
        self.assertEqual(data["rows"][1]["exact"], 3)
        self.assertEqual(data["rows"][1]["reference_duplicates"], 1)
        self.assertEqual(data["rows"][1]["candidate_duplicates"], 1)

    def test_five_misses_and_one_changed(self):
        common = "".join(map(hit, range(7, 1633)))
        reference = "".join(map(hit, range(7))) + common
        candidate = common + hit(1, 41) + hit(0) + hit(1633)
        data = self.compare(1, *self.stage("out", "m8", reference, candidate),
                            "--missing", "miss.m8", "--details", "diff.tsv")
        row = data["rows"][0]
        self.assertEqual([row[k] for k in ("exact", "changed", "missing", "extra")], [1627, 1, 5, 1])
        self.assertEqual([row[k] for k in ("reference_pairs", "candidate_pairs", "shared_pairs",
                                         "missing_pairs", "extra_pairs")], [1633, 1629, 1628, 5, 1])
        self.assertEqual((self.root / "miss.m8").read_text(), "".join(hit(i) for i in range(2, 7)))
        self.assertEqual(len((self.root / "diff.tsv").read_text().splitlines()), 8)
        self.assertEqual(data["rows"][1]["first_absent"], "out")

    def test_first_observed_stage_and_duplicate_deficit(self):
        pair = "q1\tt1\n"
        data = self.compare(1, *self.stage("input", "bytes", b"\x00", b"\x00"),
                            *self.stage("filter", "pairs", pair*2, pair),
                            *self.stage("score", "pairs", pair, ""),
                            *self.stage("final", "m8", hit(1), ""), "--details", "all.tsv")
        self.assertEqual(data["summary"]["first_divergence"], "filter")
        with (self.root / "all.tsv").open() as src:
            rows = list(csv.DictReader(src, delimiter="\t"))
        self.assertEqual(data["rows"][1]["missing"], 1)
        self.assertEqual(data["rows"][1]["missing_pairs"], 0)
        self.assertEqual(data["rows"][1]["reference_duplicates"], 1)
        self.assertEqual(rows[0]["first_absent"], "")
        self.assertEqual(rows[-1]["first_deficit"], "filter")
        self.assertEqual(rows[-1]["first_absent"], "score")

    def test_change_cancels_exact_before_pairing_duplicates(self):
        a = hit(1, 42) + hit(1) + hit(1, 41)
        b = hit(1, 43) + hit(1, 42)
        data = self.compare(1, *self.stage("out", "m8", a, b), "--missing", "missing")
        self.assertEqual((self.root / "missing").read_text(), hit(1, 41))
        self.assertIsNone(data["rows"][1]["first_absent"])

    def test_bounded_examples_complete_details(self):
        data = self.compare(1, *self.stage("out", "m8", "".join(map(hit, range(50))), ""),
                            "--details", "all.tsv")
        self.assertEqual(len(data["rows"]), 6)
        self.assertEqual(len((self.root / "all.tsv").read_text().splitlines()), 51)

    def test_candidate_trace_full_ids_and_duplicates(self):
        a, b = "x" * 81 + "a", "x" * 81 + "b"
        pair = f"q{a}\tt{a}\n"
        (self.root / "prefilter.tsv").write_text(pair * 2 + f"q{b}\tt{b}\n")
        (self.root / "aligned.tsv").write_text(pair)
        (self.root / "retained.tsv").write_text(pair)
        data = self.compare(1, *self.stage("earlier", "pairs", pair, ""),
                            *self.stage("final", "m8", hit(a)*2 + hit(b), hit(a)),
                            "--trace-dir", ".", "--details", "all.tsv")
        fields = ["candidate_prefilter", "candidate_aligned", "candidate_retained"]
        self.assertNotIn(fields[0], data["rows"][1])
        self.assertEqual([[r[k] for k in fields] for r in data["rows"][-2:]], [[2, 1, 1], [1, 0, 0]])
        self.assertEqual(data["rows"][2]["missing_trace_100"], 1)
        self.assertEqual(data["rows"][2]["missing_trace_111"], 0)
        self.assertEqual(data["rows"][-1]["first_absent"], "final")
        with (self.root / "all.tsv").open() as src:
            rows = list(csv.DictReader(src, delimiter="\t"))
        self.assertEqual(rows[0][fields[0]], "")
        self.assertEqual(rows[-1]["query"], "q" + b)
        self.assertEqual(rows[-1][fields[0]], "1")

    def test_trace_patterns_cover_all_missing_pairs_beyond_examples(self):
        labels = ["000", "100", "110", "111", "010", "001", "000"]
        for col, stage in enumerate(["prefilter", "aligned", "retained"]):
            (self.root / (stage + ".tsv")).write_text(
                "".join(f"q{i}\tt{i}\n" for i, mask in enumerate(labels) if mask[col] == "1"))
        ref = "".join(map(hit, range(len(labels)))) + hit(0)
        data = self.compare(1, *self.stage("out", "m8", ref, ""), "--trace-dir", ".")
        row = data["rows"][0]
        self.assertEqual([row[f"missing_trace_{i:03b}"] for i in range(8)], [2, 1, 1, 0, 1, 0, 1, 1])
        self.assertFalse(any(isinstance(v, (dict, list)) for r in data["rows"] for v in r.values()))

    def test_trace_required_files_and_collision_even_without_misses(self):
        stage = self.stage("final", "m8", hit(1), hit(1)) + ["--trace-dir", "."]
        (self.root / "prefilter.tsv").write_text("q1\tt1\n")
        (self.root / "aligned.tsv").write_text("q1\tt1\n")
        self.compare(2, *stage)
        retained = self.root / "retained.tsv"
        retained.write_text("malformed\n")
        self.compare(2, *stage)
        retained.write_text("q1\tt1\n")
        self.compare(2, *stage, "--details", "retained.tsv")
        (self.root / "alias").hardlink_to(retained)
        self.compare(2, *stage, "--missing", "alias")
        self.assertEqual(retained.read_text(), "q1\tt1\n")
        self.compare(2, *self.stage("x", "pairs", "", ""), "--trace-dir", ".")
        row = self.compare(0, *stage)["rows"][0]
        self.assertEqual(sum(row[f"missing_trace_{i:03b}"] for i in range(8)), 0)

    def test_binary_chunk_boundary_and_text_prefix(self):
        prefix = b"x" * (1 << 20)
        data = self.compare(1, *self.stage("bin", "bytes", prefix + b"\x00", prefix + b"\xff"),
                            *self.stage("txt", "bytes", "abc", "ab"))
        self.assertEqual([r["first_byte_offset"] for r in data["rows"]], [len(prefix), 2])

    def test_bad_inputs_leave_no_partial_report(self):
        (self.root / "all.tsv").write_text("prior")
        for bad in ["q\tt\n", hit(1, "NaN"), hit(1, "oops"), b"\xff"]:
            self.compare(2, *self.stage("one", "pairs", "q\tt\n", ""),
                         *self.stage("out", "m8", hit(1), bad), "--details", "all.tsv")
            self.assertEqual((self.root / "all.tsv").read_text(), "prior")
        self.compare(2, "--stage", "a", "m8", "one.a", "missing")

    def test_bad_options_and_input_collision(self):
        stage = self.stage("b", "bytes", "left", "right")
        self.compare(2, *stage, *stage)
        self.compare(2, *stage, "--missing", "miss")
        self.compare(2, *stage, "--details", "b.a")
        self.compare(2, *stage, "--details", "./report.json")
        self.assertEqual((self.root / "b.a").read_text(), "left")


if __name__ == "__main__":
    unittest.main()
