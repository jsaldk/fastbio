import unittest

from compare import decode


WINNERS = "exact_tune tag=test winner=-1\n" * 4
RECEIPT = "fastbio_lt tuned=1 graph=1 checked=32 ms=0.1\n"


class Receipts(unittest.TestCase):
    def test_batch_evidence(self):
        result = decode(WINNERS + RECEIPT * 2, 1, 1)
        self.assertEqual(result["checked"], [32, 32])
        self.assertEqual(result["sum_ms"], 0.2)

    def test_missing_or_untrusted_receipts(self):
        for bad in ("", RECEIPT, WINNERS, WINNERS + RECEIPT.replace("32", "0"),
                    WINNERS + RECEIPT.replace("0.1", "nan"),
                    WINNERS + RECEIPT.replace("graph=1", "graph=0"),
                    WINNERS + RECEIPT.replace("tuned=1", "tuned=0"),
                    WINNERS + RECEIPT + "encoder byte mismatch"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode(bad, 1, 1)


if __name__ == "__main__":
    unittest.main()
