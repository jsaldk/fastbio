import json
from pathlib import Path
import re
import tempfile
import unittest

import explorer


class ExplorerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_inventory_includes_all_native_tools_and_runners(self):
        tools = explorer.catalog()
        source = (explorer.ROOT / "cli/src/main.rs").read_text()
        names = set(re.findall(r'ToolSpec\s*\{\s*name:\s*"([^"]+)"', source))
        self.assertIn("mmseqs-fast", names)
        self.assertFalse(names - tools.keys())
        self.assertEqual(tools["catpred-fast"], "Python")
        self.assertEqual(tools["jet2-fast"], "Additional")
        self.assertEqual(tools["openmm-opt"], "Opt-in")
        self.assertEqual(explorer.assemble([], [])["reports"], {})

    def test_bins_unknown_symbols_ties_and_omissions(self):
        path = self.root / "perf.txt"
        path.write_text("# header\n  2.00:  12 fn (foo) (a)\n 1.00: 13 fn (foo) (a)\n"
                        "1.50:  14 fn (foo) (b)\n2.00:  15 [unknown] (b)\n")
        result = explorer.timeline(path, limit=2, bins=2)
        self.assertEqual(result["summary"]["symbols"], 3)
        self.assertEqual(result["summary"]["omitted_samples"], 1)
        self.assertEqual(result["rows"][0]["symbol"], "fn (foo)")
        self.assertEqual(result["rows"][0]["bins"], [1, 1])
        self.assertEqual(result["bins"], [1, 3])
        path.write_text("0.00: 0xabc [unknown] ([unknown])\n")
        result = explorer.timeline(path)
        self.assertEqual(result["rows"][0]["symbol"], "[unknown] 0xabc")
        self.assertEqual(result["bins"][0], 1)

    def test_nested_image_and_symbol(self):
        self.assertEqual(explorer.split_image("fn (a) (/opt/build (release)/lib.so)"),
                         ("fn (a)", "/opt/build (release)/lib.so"))
        with self.assertRaises(ValueError):
            explorer.split_image("broken (lib (a)) extra)")

    def test_count_completed_trials_once_per_catalog_tool(self):
        paths = []
        for i, (tool, status, pairs) in enumerate([
            ("mmseqs-fast", "no win", 8), ("mmseqs-fast", "eligible", 8),
            ("catpred-fast", "variant parity mismatch", 8), ("jet2-fast", "no win", 7),
            ("openmm-opt", "eligible", 8),
        ]):
            path = self.root / str(i)
            path.write_text(json.dumps(dict(tool=tool, kind="profile", summary={"pairs_requested": 8},
                                            rows=[{"status": status, "pairs": pairs}])))
            paths.append(path)
        data = explorer.assemble(paths, [])
        self.assertEqual(data["timed_tools"], ["mmseqs-fast"])
        self.assertEqual(data["catalog_count"], sum(g in ("Native", "Python", "Additional")
                                                   for g in data["tools"].values()))

    def test_malformed_and_empty_samples(self):
        path = self.root / "input.txt"
        for text in ("", "time,ip\n", "1.20: bc test (a)\nmissing\n"):
            path.write_text(text)
            with self.assertRaises(ValueError):
                explorer.timeline(path)

    def test_preserve_runs_and_exclude_raw_arguments(self):
        path = self.root / "result.json"
        report = dict(tool="mmseqs-fast", kind="profile", summary={"winner": None},
                      rows=[{"variant": "</script><script>1"}], argv=["private-argument"])
        path.write_text(json.dumps(report))
        data = explorer.assemble([path, path], [])
        self.assertEqual(len(data["reports"]["mmseqs-fast"]), 2)
        html = explorer.render(data)
        self.assertNotIn("private-argument", html)
        self.assertNotIn("</script><script>", html)
        self.assertIn(r"\u003c/script>", html)
        for override in [dict(tool="no-such-tool"), dict(kind="bad"), dict(rows=[[1]])]:
            path.write_text(json.dumps({**report, **override}))
            with self.assertRaises(ValueError):
                explorer.assemble([path], [])


if __name__ == "__main__":
    unittest.main()
