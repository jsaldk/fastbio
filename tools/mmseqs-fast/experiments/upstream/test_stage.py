from pathlib import Path
import tempfile
import unittest

from build import disjoint
from stage import derive


class Stage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.target, self.linear, self.pool, self.out = (
            root / name for name in ("target", "linear", "pool", "inputs"))
        self.target.write_bytes(b">x\nA\n" * 575748)
        self.linear.write_bytes(b">q\nMT\n" * 9999 + b">last\nPS\nKL\n")
        self.pool.write_bytes(b">last duplicate id\nAA\n>copy\npsKl\n")

    def test_derivation(self):
        self.pool.write_bytes(self.pool.read_bytes() + b">keep description\nAr\nNG")
        derive(self.target, self.linear, self.pool, self.out)
        self.assertEqual((self.out / "search.fa").read_bytes(), b">q\nMT\n" * 1000)
        self.assertEqual((self.out / "train.fa").read_bytes(), b">keep description\nAr\nNG")
        disjoint(self.out / "train.fa", [self.linear, self.out / "search.fa"])
        with self.assertRaises(FileExistsError):
            derive(self.target, self.linear, self.pool, self.out)

    def test_reject_all_overlap_and_wrong_target_without_leaving_inputs(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            derive(self.target, self.linear, self.pool, self.out)
        self.assertFalse(self.out.exists())
        self.target.write_bytes(b">x\nA\n")
        self.pool.write_bytes(b">new\nQQ\n")
        with self.assertRaisesRegex(ValueError, "575748"):
            derive(self.target, self.linear, self.pool, self.out)
        self.assertFalse(self.out.exists())
