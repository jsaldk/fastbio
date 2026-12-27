from pathlib import Path
import tempfile
import unittest
from replay import run
from verify import catalog


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.fixture = root / "input"
        self.fixture.mkdir()
        (self.fixture / "a").write_bytes(b"fixture")
        self.tools = {k: root / k for k in ("stock", "blood", "backport")}
        for name, p in self.tools.items():
            p.write_text(f"#!/bin/sh\n# {name}\ncat a\ncp a b\n")
            p.chmod(0o700)

    def test_orders(self):
        r = run("seqtk-fast", self.tools, [], self.fixture, 1)
        self.assertEqual(len({tuple(d) for d in r["samples_ns"]}), 6)
        self.assertFalse((self.fixture / "b").exists())

    def test_catalog(self):
        rows = catalog()
        self.assertEqual(len(rows), 71)
        self.assertEqual(sum(r["group"].startswith("Python") for r in rows), 10)
        self.assertEqual(sum(r["devices"] == "CPU,GPU" for r in rows), 60)

    def test_nonfeatured_never_runs(self):
        for tool in ("bowtie2-fast", "fastgz", "fastmanifest", "fastbio-audit", "openmm-opt"):
            with self.subTest(tool=tool), self.assertRaisesRegex(ValueError, "missing from catalog"):
                run(tool, {}, [], self.fixture, 1)

    def test_removed_from_featured_table(self):
        repo = self.fixture.parent
        (repo / "README.md").write_text(
            '## Project\n## Speedups\n## Other\n<a href="tools/seqtk-fast/README.md">tool</a>')
        with self.assertRaisesRegex(ValueError, "featured Speedups"):
            catalog(repo)

    def test_failures(self):
        p = self.tools["blood"]
        original = p.read_text()
        for cmd in ("echo mismatch", "echo warning >&2", "echo changed > b", "rm a", "exit 1"):
            p.write_text(original + cmd + "\n")
            with self.assertRaises((ValueError, RuntimeError)):
                run("seqtk-fast", self.tools, [], self.fixture, 1)

    def test_duplicate(self):
        self.tools["blood"].write_bytes(self.tools["stock"].read_bytes())
        with self.assertRaises(ValueError):
            run("seqtk-fast", self.tools, [], self.fixture, 1)


if __name__ == "__main__":
    unittest.main()
