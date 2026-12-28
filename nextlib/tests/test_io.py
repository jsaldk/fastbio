"""Public NextLib paths and caller-owned streams, including unhappy paths."""
import gzip
import io
from pathlib import Path
import tempfile
import unittest

from nextlib import iter_pdb, read_fasta, read_pdb, read_pdb_many, write_fasta, write_pdb

PDB = (b"HEADER    SYNTHETIC TEST   \r\nREMARK 200 untouched \xff \nMODEL        1\r\n"
       b"ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C  \n"
       b"HETATM    2 ZN    ZN A  20       1.000   2.000   3.000  0.75 80.00          ZN  \r\n"
       b"CONECT    1    2\nENDMDL\nEND")
ROWS = [("one long label", "aa-C.*"), ("one long label", ""), ("é", "AcG"), ("", "")]


class LocalIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_lossless_pdb_and_gzip(self):
        plain, compressed = self.root / "example.pdb", self.root / "sample.pdb.gz"
        self.assertEqual(write_pdb(plain, PDB), len(PDB))
        self.assertEqual(plain.read_bytes(), PDB)
        self.assertEqual(write_pdb(compressed, iter_pdb(plain, block_size=7)), len(PDB))
        self.assertEqual(gzip.decompress(compressed.read_bytes()), PDB)
        self.assertEqual(read_pdb(compressed), PDB)
        self.assertEqual(b"".join(iter_pdb(compressed, block_size=1)), PDB)
        other = self.root / "second.PDB.GZ"
        write_pdb(other, PDB)
        self.assertEqual(other.read_bytes(), compressed.read_bytes())

    def test_binary_streams(self):
        target = io.BytesIO()
        write_pdb(target, [PDB[:3], b"", PDB[3:]])
        target.seek(0)
        self.assertEqual(read_pdb(target), PDB)
        self.assertFalse(target.closed)
        with self.assertRaises(TypeError):
            read_pdb(io.StringIO("invalid"))
        with self.assertRaises(ValueError):
            list(iter_pdb(target, block_size=0))

    def test_ordered_duplicates_empty_and_missing(self):
        a, b = self.root / "a.pdb", self.root / "b.pdb.gz"
        write_pdb(a, PDB)
        write_pdb(b, b"")
        for workers in (1, 2, 4):
            requests = [a, self.root / "missing", b, b, a]
            self.assertEqual(list(read_pdb_many(iter(requests), workers=workers)),
                             [PDB, None, b"", b"", PDB])
        b.write_bytes(b"corrupt")
        with self.assertRaises(gzip.BadGzipFile):
            list(read_pdb_many([a, b], workers=2))
        with self.assertRaises(ValueError):
            list(read_pdb_many([], workers=0))

    def test_bounded_prefetch(self):
        def requests():
            yield self.root / "first"
            yield self.root / "second"
            raise RuntimeError("no third item")

        results = read_pdb_many(requests(), workers=2)
        self.assertIsNone(next(results))
        results.close()

    def test_ordered_fasta_roundtrip(self):
        for suffix in (".fa", ".fasta.gz"):
            path = self.root / ("items" + suffix)
            self.assertEqual(write_fasta(path, iter(ROWS), width=3), len(ROWS))
            self.assertEqual(list(read_fasta(path, block_size=2)), ROWS)
            self.assertEqual(list(read_fasta(path, header="literal")), ROWS)
        self.assertEqual((self.root / "items.fa").read_text(),
                         ">one long label\naa-\nC.*\n>one long label\n>é\nAcG\n>\n")
        self.assertEqual((self.root / "items.fa").read_bytes(),
                         gzip.decompress((self.root / "items.fasta.gz").read_bytes()))

    def test_streaming_and_borrowed_handles(self):
        target = io.StringIO()

        def records():
            yield "name first", "A C"
            self.assertEqual(target.getvalue(), ">name first\nA C\n")
            yield "name second", "x" * 140000

        self.assertEqual(write_fasta(target, records()), 2)
        target.seek(0)
        result = list(read_fasta(target, header="id"))
        self.assertEqual(result, [("name", "A C"), ("name", "x" * 140000)])
        self.assertFalse(target.closed)

    def test_failures_preserve_files(self):
        for suffix in (".txt", ".gz"):
            path = self.root / ("input" + suffix)
            path.write_bytes(b"prior bytes")
            for fn, items in ((write_pdb, [b"ok", "text"]), (write_fasta, [("ok", "X"), ("bad", 1)])):
                with self.assertRaises(FileExistsError):
                    fn(path, items)
                with self.assertRaises(TypeError):
                    fn(path, items, overwrite=True)
                self.assertEqual(path.read_bytes(), b"prior bytes")
                self.assertEqual(list(self.root.iterdir()), [path])
            write_fasta(path, ROWS, overwrite=True)
            self.assertEqual(list(read_fasta(path)), ROWS)
            path.unlink()

    def test_unsafe_lines_rejected(self):
        path = self.root / "missing.fa"
        for row in [("bad\nheader", "x"), ("a", "x\r>y"), ("a", "xx>x"),
                    ("a", "xx x"), ("a", "x\u2028y"), (" padded", "x")]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                write_fasta(path, [row], width=2)
            self.assertFalse(path.exists())
        with self.assertRaises(ValueError):
            write_fasta(path, ROWS, width=-1)


if __name__ == "__main__":
    unittest.main()
