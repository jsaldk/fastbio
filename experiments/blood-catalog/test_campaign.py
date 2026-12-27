"""Harness tests only. No Slurm submissions or campaign measurements."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from campaign import allocation, main, validate
from replay import digest
from reconcile import read_accounting, reconcile


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.plan = root / "plan.json"
        self.data = root / "data"
        self.data.mkdir()
        (self.data / "a").write_bytes(b"test")
        scripts = {}
        for arm in ("stock", "blood", "backport"):
            p = root / arm
            p.write_text(f"#!/bin/sh\n# {arm}\ncat a\n")
            p.chmod(0o700)
            scripts[arm] = str(p)
        self.row = dict(tool="seqkit-fast", case="unit", data_kind="real",
                        source="test-only", argv=[], fixture=str(self.data),
                        inputs={"a": digest(self.data / "a")}, programs=scripts,
                        sha256={k: digest(Path(p)) for k, p in scripts.items()},
                        commits={k: "a"*40 for k in scripts})
        self.env = dict(SLURM_JOB_ID="3", SLURM_ARRAY_JOB_ID="2", SLURM_ARRAY_TASK_ID="0",
                        SLURM_JOB_NODELIST="testnode", SLURM_JOB_PARTITION="test")

    def invoke(self, pin=None):
        data = json.dumps([self.row]).encode()
        self.plan.write_bytes(data)
        args = ["campaign.py", str(self.plan), "--pin", pin or hashlib.sha256(data).hexdigest()]
        log = io.StringIO()
        with patch.dict(os.environ, self.env), patch("sys.argv", args), redirect_stdout(log):
            rc = main()
        return rc, json.loads(log.getvalue())

    def test_exact_case(self):
        rc, receipt = self.invoke()
        self.assertEqual(rc, 0)
        self.assertEqual(receipt["job"], "3")
        result = receipt["result"]
        self.assertEqual(len(result["samples_ns"]), 12)
        self.assertEqual(set(result["median_ms"]), set(self.row["programs"]))
        self.assertEqual(set(result["max_rss_kib"]), set(self.row["programs"]))

    def test_four_way_and_missing_asm(self):
        p = self.plan.parent / "asm"
        p.write_text("#!/bin/sh\n# fourth test double\ncat a\n")
        p.chmod(0o700)
        self.row["programs"]["asm"] = str(p)
        with self.assertRaises(ValueError):
            validate([self.row])
        self.row["sha256"]["asm"] = digest(p)
        self.row["commits"]["asm"] = "b"*40
        rc, receipt = self.invoke()
        self.assertEqual(rc, 0)
        self.assertEqual(len(receipt["result"]["samples_ns"]), 48)
        log = self.plan.parent / "2_0.log"
        accounting = read_accounting("2_0|COMPLETED|0:0|testnode|test", "2")
        def collect():
            log.write_text(json.dumps(receipt))
            return reconcile(self.plan.read_bytes(), "2", log.parent, accounting)
        self.assertEqual(collect()["four_way_tools"], ["seqkit-fast"])
        del receipt["result"]["samples_ns"][0]["asm"]
        self.assertEqual(collect()["four_way_tools"], [])
        p.write_text("#!/bin/sh\nprintf Test\n")
        self.row["sha256"]["asm"] = digest(p)
        rc, failure = self.invoke()
        self.assertEqual(rc, 1)
        self.assertIn("asm on stdout", failure["reason"])
        self.assertNotIn("result", failure)

    def test_asm_pair(self):
        for key in ("programs", "sha256", "commits"):
            del self.row[key]["backport"]
            self.row[key]["asm"] = self.row[key].pop("blood")
        rc, receipt = self.invoke()
        self.assertEqual(rc, 0)
        rows = receipt["result"]["samples_ns"]
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(tuple(r) == ("asm", "stock") for r in rows), 24)
        log = self.plan.parent / "2_0.log"
        accounting = read_accounting("2_0|COMPLETED|0:0|testnode|test", "2")
        def collect():
            log.write_text(json.dumps(receipt))
            return reconcile(self.plan.read_bytes(), "2", log.parent, accounting)
        self.assertEqual(collect()["four_way_tools"], [])
        self.assertEqual(collect()["asm_pair_tools"], ["seqkit-fast"])
        rows.pop()
        self.assertEqual(collect()["asm_pair_tools"], [])
        del self.row["programs"]["asm"]
        with self.assertRaises(ValueError):
            validate([self.row])

    def test_accounting(self):
        _, receipt = self.invoke()
        log = self.plan.parent / "2_0.log"
        log.write_text(json.dumps(receipt))
        def report(text):
            return reconcile(self.plan.read_bytes(), "2", log.parent, read_accounting(text, "2"))
        ok = "2_0|COMPLETED|0:0|testnode|test"
        self.assertEqual(report(ok)["exact_cases"], 1)
        self.assertEqual(len(report(ok)["unplanned_tools"]), 70)
        for text in ("", ok.replace("2_0", "1_0"), ok.replace("testnode", "other"),
                     ok.replace("0:0", "1:0"), ok.replace("COMPLETED", "RUNNING")):
            r = report(text)
            self.assertEqual(r["exact_cases"], 0)
            self.assertNotIn("speedup", r["cases"][0])
        receipt["result"]["samples_ns"].pop()
        log.write_text(json.dumps(receipt))
        self.assertEqual(report(ok)["exact_cases"], 0)
        log.unlink()
        self.assertEqual(report(ok)["exact_cases"], 0)

    def test_wrong_input(self):
        (self.data / "a").write_bytes(b"drift")
        rc, receipt = self.invoke()
        self.assertEqual(rc, 1)
        self.assertIn("input pin", receipt["reason"])
        self.assertNotIn("result", receipt)

    def test_wrong_binary(self):
        self.row["sha256"]["blood"] = "0"*64
        rc, receipt = self.invoke()
        self.assertEqual(rc, 1)
        self.assertIn("program pin", receipt["reason"])

    def test_wrong_output(self):
        p = Path(self.row["programs"]["backport"])
        p.write_text("#!/bin/sh\nprintf Test\n")
        self.row["sha256"]["backport"] = digest(p)
        rc, receipt = self.invoke()
        self.assertEqual(rc, 1)
        self.assertIn("stdout", receipt["reason"])
        self.assertNotIn("result", receipt)

    def test_plan_changed(self):
        with self.assertRaisesRegex(ValueError, "plan changed"):
            self.invoke("0"*64)

    def test_incomplete_coverage(self):
        self.assertEqual(len(validate([self.row])), 70)
        for kwargs in ({"programs": {}}, {"tool": "unlisted"}, {"data_kind": "synthetic"},
                       {"source": ""}, {"inputs": {}}):
            with self.assertRaises(ValueError):
                validate([dict(self.row, **kwargs)])
        with self.assertRaises(ValueError):
            validate([self.row, self.row])

    def test_allocation(self):
        for field in ("SLURM_JOB_NODELIST", "SLURM_JOB_PARTITION", "SLURM_JOB_ID"):
            with self.assertRaises(ValueError):
                allocation(dict(self.env, **{field:"PuMa01"}), "local")
        for env, host in [({}, "local"), (self.env, "PUMA")]:
            with self.assertRaises(ValueError):
                allocation(env, host)


if __name__ == "__main__":
    unittest.main()
