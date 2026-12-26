import json
import os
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
        affinity = sorted(os.sched_getaffinity(0))
        self.assertEqual(data["summary"]["affinity_cpus"], len(affinity))
        self.assertEqual(data["inherited_affinity"], affinity)
        for sample in data["samples"]["same"]:
            for side in ("base", "variant"):
                cpu = sample[side + "_user_ms"] + sample[side + "_system_ms"]
                self.assertGreater(cpu, 0)
                self.assertAlmostEqual(sample[side + "_effective_cores"], cpu / sample[side + "_ms"])

    def test_cpu_averages_are_wall_weighted_and_do_not_decide_winners(self):
        pairs = [dict(base_ms=t, variant_ms=t, base_kib=1, variant_kib=1,
                      base_user_ms=6, base_system_ms=2, variant_user_ms=1, variant_system_ms=0)
                 for t in (1, 3, 1, 3)]
        row = trials.summarize(pairs, 1.05)
        self.assertEqual(row["base_effective_cores"], 4)
        self.assertEqual(row["variant_effective_cores"], 0.5)
        self.assertEqual(row["status"], "no win")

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

    def test_unjoined_workers_invalidate_and_are_reaped(self):
        commands = ["raise SystemExit(0)", "raise SystemExit(4)", "time.sleep(20)"]
        options = ["--timeout", "1"]
        for n, command in enumerate(commands):
            exe = self.binary(f"worker{n}", f"""
import subprocess, sys, time
from pathlib import Path
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
Path({str(self.root / f'pid{n}')!r}).write_text(str(worker.pid))
print("ok", flush=True)
{command}
""")
            options.extend(["--candidate", f"bad{n}={exe}"])
        data = self.compare(*options, status=1)
        self.assertEqual([r["status"] for r in data["rows"]],
                         ["variant unjoined workers", "variant exit 4 with unjoined workers",
                          "variant timeout"])
        self.assertIsNone(data["summary"]["winner"])
        for n in range(len(commands)):
            pid = int((self.root / f"pid{n}").read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_order_bias_and_threshold(self):
        def status(times):
            pairs = [dict(base_ms=10, variant_ms=t, variant_kib=1, base_kib=1,
                          base_user_ms=1, base_system_ms=0, variant_user_ms=1, variant_system_ms=0)
                     for t in times]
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

    def test_denied_perf_keeps_wall_trials(self):
        denied = self.binary("denied", "raise SystemExit(255)")
        with patch.object(trials.shutil, "which", return_value=str(denied)):
            data = self.compare("--candidate", f"same={self.reference}", "--perf")
        self.assertEqual(data["rows"][0]["perf"], "unavailable")
        self.assertEqual(data["rows"][0]["pairs"], 4)


if __name__ == "__main__":
    unittest.main()
