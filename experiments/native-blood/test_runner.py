import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class RunnerTests(unittest.TestCase):
    def test_selected_tools(self):
        self.assertEqual(len(run.TOOLS), 10)
        values = [c["score"] for c in run.TOOLS.values()]
        self.assertEqual(values, sorted(values, reverse=True))
        for case in run.TOOLS.values():
            with self.subTest(path=case["path"]):
                changed, old, call, _ = run.source(case)
                self.assertNotIn(old, changed)
                self.assertEqual(changed.count("fn fb_decimal("), 1)
                self.assertIn(case["name"], call)

    def test_drift_or_duplicate_helper(self):
        case = run.TOOLS["snap"]
        fn = run.source(case)[1]
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "REPO", Path(tmp)):
            file = Path(tmp) / case["path"]
            file.parent.mkdir(parents=True)
            for raw in ("", fn.replace("20", "21"), fn + "\n" + fn):
                file.write_text(raw)
                with self.assertRaises(ValueError):
                    run.source(case)

    def test_byte_order_and_boundary(self):
        for other in ([b"ab"], [b"b", b"a"], [b"a", b"b\n"]):
            with self.assertRaises(ValueError):
                run.compare([b"a", b"b"], other)

    def test_untouched_workload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "fixture", return_value=([], [], [])):
            (Path(tmp) / "blood").symlink_to("/bin/true")
            with self.assertRaisesRegex(RuntimeError, "no coverage"):
                run.cli("snap", Path(tmp), 17, 2)

    def test_paired_median(self):
        rows = [dict(rust=1, blood=1), dict(rust=20, blood=10), dict(rust=900, blood=100)]
        result = run.summary(rows)
        self.assertEqual(result["speedup"], 2.0)
        self.assertEqual(result["wins"], 2)


if __name__ == "__main__":
    unittest.main()
