from pathlib import Path
import tempfile
import unittest

from export_3di import export


class Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "fold_ss"
        self.kind = self.root / "fold_ss.dbtype"
        self.index = self.root / "fold_ss.index"
        self.out = self.root / "out.fa"
        self.db.write_bytes(b"Ac\nX\n\0Vh\n\0")
        self.kind.write_bytes(bytes(4))
        self.index.write_bytes(b"42\t6\t4\n11\t0\t6\n")

    def test_exact_key_order_and_mask(self):
        self.assertEqual(export(self.db, self.out), (2, 5))
        self.assertEqual(self.out.read_bytes(), b">42\nVh\n>11\nAcX\n")
        with self.assertRaises(FileExistsError):
            export(self.db, self.out, True)
        self.assertEqual(self.out.read_bytes(), b">42\nVh\n>11\nAcX\n")

    def test_sharded_crossing_and_uppercase(self):
        raw = self.db.read_bytes()
        self.db.unlink()
        (self.root / "fold_ss.0").write_bytes(raw[:2])
        (self.root / "fold_ss.1").write_bytes(raw[2:])
        export(self.db, self.out, True)
        self.assertEqual(self.out.read_bytes(), b">42\nVH\n>11\nACX\n")

    def test_reject_malformed_or_compressed(self):
        for row in [b"9\t1\t42", b"42\t0\t5", b"8\t0\t10", b"3\t1\t0", b"bad"]:
            self.index.write_bytes(b"42\t6\t4\n" + row)
            with self.assertRaises(ValueError):
                export(self.db, self.out)
            self.assertFalse(self.out.exists())
        self.index.write_bytes(b"11\t0\t6\n")
        self.kind.write_bytes((1 << 31).to_bytes(4, "little"))
        with self.assertRaisesRegex(ValueError, "uncompressed"):
            export(self.db, self.out)


if __name__ == "__main__":
    unittest.main()
