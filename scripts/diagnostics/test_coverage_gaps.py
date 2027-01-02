import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import coverage_gaps as gaps


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.report("base", {1})

    def report(self, name, hits, edge="-"):
        path = self.root / (name + ".lcov")
        rows = [f"DA:{i},{int(i in hits)}" for i in range(1, 6)]
        rows += [f"BRDA:1,0,0,{edge}", "BRDA:1,0,1,1", "BRF:2", "LF:5", "end_of_record"]
        path.write_text("SF:lib.rs\n" + "\n".join(rows) + "\n")
        return path

    def test_selects_complementary_cases(self):
        cases = {"b": self.report("b", {2, 3, 4}), "a": self.report("a", {2, 3, 4}),
                 "c": self.report("c", {5}, "1")}
        result = gaps.analyze("tool", self.base, cases)
        self.assertEqual([r["case"] for r in result["rows"]], ["a", "c"])
        self.assertEqual(result["rows"][1]["new_branches"], 1)
        self.assertEqual(result["summary"]["remaining_lines"], 0)
        self.assertEqual(result["summary"]["remaining_branches"], 0)
        partial = gaps.analyze("tool", self.base, cases, budget=1, limit=1)
        self.assertEqual(partial["summary"]["omitted_gap_sites"], 1)
        self.assertFalse(partial["rows"][-1]["uncovered_line"])
        self.assertEqual(partial["rows"][-1]["uncovered_branches"], 1)

    def test_incomplete_and_incompatible(self):
        other = self.root / "other.lcov"
        src = self.base.read_text()
        for bad in ("", src.split("end_of_record")[0], src.replace("LF:5", "LF:6"),
                    src.replace("DA:1,1", "DA:1,-1"), src.replace("lib.rs", "changed.rs"),
                    src.replace("BRDA:1,0,1", "BRDA:1,0,3")):
            other.write_text(bad)
            with self.assertRaises(ValueError):
                gaps.analyze("tool", self.base, {"bad": other})

    def test_cli_discovery_and_overwrite_guard(self):
        sample = self.report("edge", {4})
        out = self.root / "out.json"
        cmd = [sys.executable, gaps.__file__, "--tool", "foo", "--baseline",
               self.base, "--cases", self.root, "--out"]
        subprocess.run(cmd + [out], check=True)
        result = json.loads(out.read_text())
        self.assertEqual((result["kind"], result["tool"]), ("coverage", "foo"))
        self.assertEqual(result["summary"]["cases"], 1)
        self.assertEqual(result["rows"][0]["case"], "edge.lcov")
        before = sample.read_bytes()
        self.assertEqual(subprocess.run(cmd + [sample], capture_output=True).returncode, 2)
        self.assertEqual(sample.read_bytes(), before)

    @unittest.skipUnless(shutil.which("gcc") and shutil.which("gcov"), "requires GCC and gcov")
    def test_native_branch_replay(self):
        def run(*cmd):
            subprocess.run(cmd, check=True, cwd=self.root, capture_output=True)
        (self.root / "demo.c").write_text(
            "int main(int n, char **argv) {\n"
            "  if (n > 1)\n    return argv[1][0] == 0;\n  return 0;\n}\n")
        run("gcc", "--coverage", "-O0", "demo.c", "-o", "demo")
        run("./demo")
        run("gcov", "-j", "-b", "demo.c")
        profile = self.root / "demo.gcov.json.gz"
        baseline = profile.rename(self.root / "base.gcov.json.gz")
        (self.root / "demo.gcda").unlink()
        run("./demo", "edge")
        run("gcov", "-j", "-b", "demo.c")
        result = gaps.analyze("demo", baseline, {"edge": profile})
        self.assertEqual(result["rows"][0]["new_branches"], 1)
        self.assertGreaterEqual(result["rows"][0]["new_lines"], 1)
        self.assertEqual(result["summary"]["remaining_branches"], 0)


if __name__ == "__main__":
    unittest.main()
