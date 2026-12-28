import unittest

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
