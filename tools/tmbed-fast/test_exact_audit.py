"""Audit controls must not hide an unstable producer behind a cache hit."""
import os
import unittest
from unittest.mock import patch

from test_exact_cache import RUNNERS, load_runner


class Audit(unittest.TestCase):
    def setUp(self):
        self.runner = load_runner(RUNNERS[0])

    def test_detect_missed_native_control(self):
        check = self.runner._check_native_mode
        with patch.dict(os.environ, CATAPRO_DISABLE_AUTOTUNE="1"):
            with self.assertRaisesRegex(RuntimeError, "autotuning"):
                check("")
            check("[catapro-fast] autotune=off bucket=1024")
            with self.assertRaisesRegex(RuntimeError, "precision"):
                check("[catapro-fast] autotune=off bucket=1024\n[catapro-fast] FP16 overflow detected")

    def test_audit_set_order_and_signed_zero(self):
        import torch
        a, b = torch.tensor([1.0]).half(), torch.tensor([-0.0]).half()
        def info(keys):
            with patch.object(self.runner, "warn") as log, patch.dict(os.environ, ENZO_PROTT5_AUDIT="1"):
                self.runner._audit_rows(keys, {"first": a, "second": b})
                return log.call_args.args[0].split()[1:]
        x = info(["first", "second"])
        y = info(["second", "first"])
        self.assertNotEqual(x[0], y[0])
        self.assertEqual(x[1:], y[1:])
        b[0] = 0.0
        self.assertNotEqual(x[2], info(["first", "second"])[2])

    def test_controls_separate_cache_entries(self):
        def key():
            return self.runner._exact_recipe(RUNNERS[0], RUNNERS[0], 1024, "rt", "dev", ["X"])
        keys = set()
        for name in ("CATAPRO_DISABLE_AUTOTUNE", "CATAPRO_CUDA_MAX_TOKENS", "CATAPRO_DISABLE_GRAPHS"):
            with patch.dict(os.environ, {name: "1"}):
                keys.add(key())
        self.assertEqual(len(keys | {key()}), 4)
