"""Portable and optional CPython paths must agree with the text contract."""
import gzip
import io
import random
import unittest
from unittest.mock import patch

from nextlib import fasta


def reference(text, indented, splitlines):
    current, result = None, []
    for line in text.splitlines() if splitlines else text.split("\n"):
        if (line.strip() if indented else line).startswith(">"):
            current = [line.strip()[1:].strip(), ""]
            result.append(current)
        elif current is not None:
            current[1] += line.strip()
    return list(map(tuple, result))


class Fasta(unittest.TestCase):
    def compare(self, text):
        for indented in (True, False):
            for splitlines in (True, False):
                expected = reference(text, indented, splitlines)
                for block in (1, 13, 65536):
                    opts = dict(indented=indented, splitlines=splitlines, block_size=block)
                    actual = list(fasta.records(io.StringIO(text), **opts))
                    self.assertEqual(expected, actual)
                    sizes = list(fasta.lengths(io.StringIO(text), **opts))
                    self.assertEqual([len(s) for _, s in expected], sizes)

    def test_fragment_boundaries(self):
        rng = random.Random(421)
        for scanner in (None, fasta._scan):
            with patch.object(fasta, "_scan", scanner):
                for _ in range(100):
                    pool = [">one desc", ">one", "", "  >two", ">", "x *.-", "q>r",
                            "  ", "\t> x ", "v", "AcG", "x\v>y", "é\u2028>more"]
                    if rng.randrange(2):
                        pool = pool[:-2]
                    self.compare("\n".join(rng.choices(pool, k=rng.randrange(1, 40))))

    def test_long_lines_and_many_fragments(self):
        text = ">id\n" + "t" * 140000 + "\n" + " s \n" * 250 + ">empty"
        self.compare(text)

    def test_headers_and_validation(self):
        text = "junk\n>  ID  ℤ   \nA\n>ID\n"
        self.assertEqual(list(fasta.records(io.StringIO(text), header="id")), [("ID", "A"), ("ID", "")])
        self.assertEqual(next(fasta.records(io.StringIO(text), header="literal")), ("  ID  ℤ", "A"))
        with self.assertRaisesRegex(ValueError, "leading"):
            list(fasta.records(io.StringIO(text), preamble_error="leading"))
        with self.assertRaises(IndexError):
            list(fasta.records(io.StringIO(">\na"), header="id"))
        with self.assertRaises(ValueError):
            list(fasta.records(io.StringIO(""), block_size=0))

    def test_gzip_and_universal_newlines(self):
        raw = gzip.compress(b">a\r\nx\rY\r\n>b\nz")
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as source:
            self.assertEqual(list(fasta.records(source, block_size=3)), [("a", "xY"), ("b", "z")])

    def test_native_boundaries(self):
        if fasta._scan is None:
            self.skipTest("build the native scanner first")
        self.assertIsNone(fasta._scan("ℤ", True, False, False))
        self.assertEqual(fasta._scan("line\n>x\ny\n", False, False, False),
                         [(None, "line"), ("x", "y")])
        self.assertEqual(fasta._scan("", True, True, True), [])


if __name__ == "__main__":
    unittest.main()
