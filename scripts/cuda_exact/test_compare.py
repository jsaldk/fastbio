import unittest
import struct
import tempfile
from pathlib import Path

from diagnose import inspect, difference

from compare import decode, device, eligible


WINNERS = "exact_tune tag=test winner=-1\n" * 4
RECEIPT = "fastbio_lt tuned=1 graph=1 checked=32 ms=0.1\n"


class Receipts(unittest.TestCase):
    def test_host_and_device_checks(self):
        self.assertFalse(eligible("reserved", "login", {"SLURM_NODELIST": "RESERVED[01-02]"}))
        self.assertFalse(eligible(" ", "login", {}))
        log = "fastbio_lt sm=90 pci=0000:01:00.0 uuid=" + "a"*32 + " runtime=13020 driver=13020 gpu=H100"
        self.assertIn("H100", device(log, "sm_90"))
        with self.assertRaises(ValueError):
            device(log, "sm_89")
        with self.assertRaises(ValueError):
            device(log + "\n" + log.replace("01:00", "02:00"), "sm_90")

    def test_locate_fp32_and_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "0.bin"), Path(d, "1.bin")
            header = b"ESM2EMBS" + struct.pack("<III", 1, 2, 1) + b"x" + struct.pack("<I", 2)
            a.write_bytes(header + struct.pack("<4f", 0, 0, 0, 0))
            b.write_bytes(header + struct.pack("<4f", 0, 0, 0, -0.0))
            diff = difference(a, b)
            self.assertEqual((diff["record"], diff["token"], diff["channel"]), (0, 1, 1))
            self.assertEqual(diff["word_hex_le"], ["00000000", "00000080"])
            b.write_bytes(header)
            self.assertEqual(difference(a, b)["offset"], len(header))

    def test_separate_stock_and_batch_drift(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in (0, 1, 3):
                (root / f"{i}.log").write_text(
                    f"fastbio_lt sm={89 if i == 1 else 90}\nfastbio_lt incumbent={i}\n"
                    + RECEIPT.replace("32", str(24 if i == 1 else 32)))
                (root / f"{i}.bin").write_bytes(b"b" if i == 3 else b"a")
            stock, arm = inspect(root)["comparisons"]
            self.assertEqual(stock["pair"], [0, 3])
            self.assertFalse(stock["same_incumbents"])
            self.assertEqual(stock["file_diff"]["offset"], 0)
            self.assertFalse(arm["same_device"])
            self.assertFalse(arm["same_batches"])
            self.assertIsNone(arm["file_diff"])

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
