import argparse
import json
import sys
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import probe


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plugin = self.root / "libOpenMMOpt.so"
        self.plugin.write_bytes(b"fixture")
        self.banner = "openmm-opt: PME, alpha 2.92029 /nm, mesh 56x56x56, float precision\n"

    def test_isolation(self):
        with patch.dict(os.environ, {"OPENMM_OPT_DISABLE": "1",
                                     "OPENMM_OPT_ELECTROSTATICS": "prolate",
                                     "OPENMM_OPT_OTHER": "1", "PYTHONPATH": "/tmp"}):
            stock = probe.child_env("stock")
            self.assertEqual(stock["OPENMM_OPT_DISABLE"], "1")
            self.assertNotIn("OPENMM_OPT_ELECTROSTATICS", stock)
            opt = probe.child_env("pme")
            self.assertEqual(opt["OPENMM_OPT_ELECTROSTATICS"], "pme")
            self.assertEqual(opt["OPENMM_OPT_DISABLE"], "1")
            self.assertNotIn("OPENMM_OPT_OTHER", opt)
            self.assertNotIn("PYTHONPATH", opt)
            self.assertEqual(os.environ["OPENMM_OPT_DISABLE"], "1")

    def test_stderr(self):
        probe.check_stderr("pme", self.banner)
        probe.check_stderr("prolate", "")
        probe.check_stderr("stock", "")
        for arm, msg in [("stock", self.banner), ("prolate", self.banner),
                         ("pme", ""), ("pme", self.banner + "fallback"),
                         ("pme", self.banner.replace("float", "double")),
                         ("prolate", "stock kernel")]:
            with self.subTest(arm=arm, msg=msg), self.assertRaises(RuntimeError):
                probe.check_stderr(arm, msg)

    def test_binary_pin_and_fixture(self):
        pin = probe.sha256(self.plugin)
        self.assertEqual(probe.check_binary(self.plugin, pin), pin)
        with self.assertRaises(RuntimeError):
            probe.check_binary(self.plugin, "0" * 64)
        with self.assertRaises(ValueError):
            probe.check_fixture(self.plugin.read_bytes())

    def test_native_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            probe.check_loop((False, "unsupported"))
        probe.check_loop((True, ""))

    def test_comparison(self):
        stock = dict(openmm="8.4.0", system="system", seconds=3, energy=-7,
                     gpu="GPU", forces=[3, 0, 4], atoms=1)
        opt = dict(stock, forces=[3, 0, 4.0002], seconds=2, energy=-7.0005)
        result = probe.compare(stock, opt)
        self.assertAlmostEqual(result["speedup"], 1.5)
        self.assertAlmostEqual(result["force_rel_rms"], 4e-5)
        self.assertAlmostEqual(result["abs_dE_per_atom_kJ_mol"], 0.0005)
        for override in [dict(forces=stock["forces"]), dict(forces=[3, 0, 4.01]),
                         dict(forces=[3, 0]), dict(forces=[3, 0, float("nan")]),
                         dict(energy=-8), dict(openmm="8.4.1"), dict(gpu="other"),
                         dict(system="changed"), dict(seconds=0), dict(seconds=float("nan"))]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                probe.compare(stock, dict(opt, **override))

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
    @patch.object(probe, "check_fixture")
    def test_fresh_processes(self, fixture_check):
        config = argparse.Namespace(stock_python=self.root / "stock", opt_python=self.root / "opt",
                                    opt_sha256="b" * 64, pdb=self.plugin)
        seen = []

        def child(cmd, **kwargs):
            arm = cmd[4]
            seen.append(arm)
            active = arm != "stock"
            self.assertEqual(cmd[0], str(config.opt_python if active else config.stock_python))
            self.assertEqual(cmd[1], "-I")
            self.assertEqual(kwargs["env"]["OPENMM_OPT_DISABLE"], "1")
            data = dict(openmm="8.4.0", system="system", seconds=2 if active else 3,
                        energy=-7, gpu="GPU", forces=[3, 0, 4.0002 if active else 4], atoms=1,
                        plugin_sha256=config.opt_sha256 if active else None, native_loop=active)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(data), self.banner if arm == "pme" else "")

        with patch.object(subprocess, "run", side_effect=child):
            result = probe.run(config)
        self.assertEqual(seen, ["stock", "pme", "prolate"])
        self.assertFalse(result["automatic_promotion"])
        self.assertEqual(result["results"]["pme"]["speedup"], 1.5)
        self.assertNotIn("forces", result["results"]["stock"])
        fixture_check.assert_called_once()

    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"})
    def test_refuse_multiple_devices(self):
        with self.assertRaisesRegex(ValueError, "one allocated"):
            probe.run(None)

    def test_cli_no_driver(self):
        proc = subprocess.run([sys.executable, str(Path(probe.__file__)), "--help"],
                              text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--opt-sha256", proc.stdout)


if __name__ == "__main__":
    unittest.main()
