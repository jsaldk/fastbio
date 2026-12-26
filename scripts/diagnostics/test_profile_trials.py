import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import profile_trials as trials


class Trials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = self.binary("reference", "print('ok')")
        self.out = self.root / "report.json"

    def binary(self, name, body):
        path = self.root / name
        path.write_text(f"#!{sys.executable}\n" + body + "\n")
        path.chmod(0o700)
        return path

    def compare(self, *options, status=0):
        rc = trials.main(["--tool", "fixture", "--out", str(self.out),
                          "--baseline", str(self.reference), "--pairs", "4",
                          "--warmups", "0", *options])
        self.assertEqual(rc, status)
        return json.loads(self.out.read_text())

    def test_orders_and_missing_perf(self):
        with patch.object(trials.shutil, "which", return_value=None):
            data = self.compare("--candidate", f"same={self.reference}", "--perf")
        self.assertEqual([x["order"] for x in data["samples"]["same"]], ["AB", "BA"] * 2)
        row = data["rows"][0]
        self.assertEqual(row["perf"], "unavailable")
        self.assertGreater(row["variant_peak_kib"], 0)
        self.assertEqual(row["bytes"], self.reference.stat().st_size)

    def test_mismatch_and_exit_cannot_win(self):
        wrong = self.binary("wrong", "print('off')")
        fails = self.binary("fails", "raise SystemExit(4)")
        data = self.compare("--candidate", f"wrong={wrong}", "--candidate", f"bad={fails}", status=1)
        self.assertEqual([r["status"] for r in data["rows"]], ["variant parity mismatch", "variant exit 4"])
        self.assertIsNone(data["summary"]["winner"])

    def test_files_are_isolated_and_argv_literal(self):
        self.reference = self.binary("writer", "import sys\nopen(sys.argv[1], 'w').write(sys.argv[2])")
        empty = self.binary("no-file", "pass")
        data = self.compare("--candidate", f"empty={empty}", "--file", "my file",
                            "--", "my file", "$(echo no)", status=1)
        self.assertEqual(data["rows"][0]["status"], "variant missing or linked output")
        self.assertEqual(data["output_sha256"], [trials.hashlib.sha256(b"$(echo no)").hexdigest()])

    def test_reject_unstable_baseline(self):
        self.reference = self.binary("unstable", f"""
from pathlib import Path
flag = Path({str(self.root / "seen")!r})
print('no' if flag.exists() else 'ok')
flag.touch()
""")
        candidate = self.binary("candidate", "print('ok')")
        data = self.compare("--candidate", f"cand={candidate}", status=1)
        self.assertTrue(data["summary"]["invalid_baseline"])
        self.assertIsNone(data["summary"]["winner"])

    def test_timeout(self):
        slow = self.binary("slow", "import time; time.sleep(10)")
        data = self.compare("--candidate", f"slow={slow}", "--timeout", "0.5", status=1)
        self.assertIn("timeout", data["rows"][0]["status"])

    def test_order_bias_and_threshold(self):
        def status(times):
            pairs = [dict(base_ms=10, variant_ms=t, variant_kib=1, base_kib=1) for t in times]
            return trials.summarize(pairs, 1.05)["status"]
        self.assertEqual(status([8] * 4), "eligible")
        self.assertEqual(status([9.9] * 4), "no win")
        self.assertEqual(status([6, 9, 6, 14]), "no win")

    def test_profile_delta(self):
        row = dict(status="no win", base_cycles=20, variant_cycles=18,
                   base_instructions=40, variant_instructions=36)
        row.update({"base_cache-misses": 1, "variant_cache-misses": 2})
        trials.profile_delta(row)
        self.assertEqual(row["variant_ipc"], 2)
        self.assertEqual(row["base_mpki"], 25)
        self.assertIn("cache misses", row["follow_up"])
        row["status"] = "eligible"
        trials.profile_delta(row)
        self.assertIn("held-out", row["follow_up"])

    def test_counter_parser(self):
        stats = self.root / "stats"
        stats.write_text("33;;cycles;123;100.00;;\n<not supported>;;instructions;\n")
        self.assertEqual(trials.read_counters(stats), {"cycles": 33})


if __name__ == "__main__":
    unittest.main()
