#!/usr/bin/env python3
"""Offline stdlib unit tests for FastBio opt-in openmm-opt consumer."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import unittest
from contextlib import redirect_stderr
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import openmm_opt_consumer as mod  # noqa: E402


class TestOpenMMOptConsumer(unittest.TestCase):
    def test_opt_in_required(self) -> None:
        ok, reason = mod.check_opt_in(False, env={})
        self.assertFalse(ok)
        self.assertIn("allow-experimental-openmm-opt", reason or "")

        ok_flag, _ = mod.check_opt_in(True, env={})
        self.assertTrue(ok_flag)

        ok_env, _ = mod.check_opt_in(False, env={"FASTBIO_EXPERIMENTAL_OPENMM_OPT": "1"})
        self.assertTrue(ok_env)

    def test_scope_refuses_triclinic_double(self) -> None:
        ok, reason = mod.validate_scope(
            cases=["dhfr_triclinic"],
            precision="double",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
        )
        self.assertFalse(ok)
        self.assertIn("triclinic double-precision", reason or "")

        ok_mix, _ = mod.validate_scope(
            cases=["dhfr_triclinic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
        )
        self.assertTrue(ok_mix)

    def test_scope_refuses_tethered_and_out_of_scope_and_ljpme(self) -> None:
        ok_t, reason_t = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=True,
            out_of_scope=False,
            nonbonded_method="PME",
        )
        self.assertFalse(ok_t)
        self.assertIn("tethered", reason_t or "")

        ok_o, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=True,
            nonbonded_method="PME",
        )
        self.assertFalse(ok_o)

        ok_lj, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="LJPME",
        )
        self.assertFalse(ok_lj)

    def test_kermix_box_guard(self) -> None:
        ok_in, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
            kermix_box_guard=True,
            box_lengths_angstrom=(66.89, 66.89, 66.89),
        )
        self.assertTrue(ok_in)

        ok_out, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
            kermix_box_guard=True,
            box_lengths_angstrom=(55.0, 55.0, 55.0),
        )
        self.assertFalse(ok_out)

    def test_stderr_allowlist_matches_pocketatlas_contract(self) -> None:
        banner = "openmm-opt: PME, alpha 2.92029 /nm, mesh 56x56x56, float precision\n"
        ok, bad, fb = mod.validate_arm_stderr("pme", banner)
        self.assertTrue(ok)
        self.assertEqual(bad, [])
        self.assertFalse(fb)

        # Fallback or warning on pme fails closed
        ok2, bad2, fb2 = mod.validate_arm_stderr("pme", banner + "openmm-opt: falling back to stock\n")
        self.assertFalse(ok2)
        self.assertEqual(len(bad2), 1)
        self.assertTrue(fb2)

        # Any stderr on stock or prolate fails closed
        ok3, _, fb3 = mod.validate_arm_stderr("prolate", banner)
        self.assertFalse(ok3)
        self.assertTrue(fb3)
        ok4, _, fb4 = mod.validate_arm_stderr("stock", "warning\n")
        self.assertFalse(ok4)
        self.assertTrue(fb4)

    def test_loaded_vs_active_distinction(self) -> None:
        # Loaded but bitwise-equal to stock => NOT active
        st1 = mod.classify_backend_state(
            plugin_loaded=True,
            native_loop_verified=True,
            bitwise_equal_to_stock=True,
            fallback_detected=False,
        )
        self.assertTrue(st1["loaded"])
        self.assertFalse(st1["active"])

        # Loaded, native loop verified, differs from stock, no fallback => active
        st2 = mod.classify_backend_state(
            plugin_loaded=True,
            native_loop_verified=True,
            bitwise_equal_to_stock=False,
            fallback_detected=False,
        )
        self.assertTrue(st2["loaded"])
        self.assertTrue(st2["active"])
        self.assertFalse(st2["fallback"])

        # Fallback detected => NOT active
        st3 = mod.classify_backend_state(
            plugin_loaded=True,
            native_loop_verified=True,
            bitwise_equal_to_stock=False,
            fallback_detected=True,
        )
        self.assertTrue(st3["loaded"])
        self.assertFalse(st3["active"])
        self.assertTrue(st3["fallback"])

    def test_cli_refuses_without_opt_in_and_bad_dso_hash(self) -> None:
        buf = io.StringIO()
        with redirect_stderr(buf):
            rc = mod.main([
                "--opt-python", sys.executable,
                "--stock-python", sys.executable,
                "--fixture-dir", ".",
            ])
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(buf.getvalue())["code"], "opt_in_required")

        fake_stock = (0, json.dumps({"spec_present": False, "loaded": False}), "")
        fake_dis = (0, json.dumps({"spec_present": True, "loaded": False}), "")
        fake_opt = (0, json.dumps({"spec_present": True, "loaded": True, "dso_sha256": "deadbeef"}), "")
        buf2 = io.StringIO()
        with mock.patch.object(mod, "_run_subprocess", side_effect=[fake_stock, fake_dis, fake_opt]):
            with redirect_stderr(buf2):
                rc2 = mod.main([
                    "--allow-experimental-openmm-opt",
                    "--opt-python", sys.executable,
                    "--stock-python", sys.executable,
                    "--fixture-dir", ".",
                    "--expected-dso-sha256", "0" * 64,
                ])
        self.assertEqual(rc2, 3)
        self.assertEqual(json.loads(buf2.getvalue())["code"], "dso_sha256_mismatch")

    def test_scope_limits_preserve_cubic_occupancy_misses(self) -> None:
        misses = mod.SCOPE_LIMITS["pocketatlas_scope"]["cubic_occupancy_misses"]
        seeds = {m["seed"] for m in misses}
        self.assertEqual(seeds, {71, 197})
        self.assertIn("triclinic_double_precision", mod.SCOPE_LIMITS["stock_only_workflows"])
        self.assertIn("tethered_custom_external_force", mod.SCOPE_LIMITS["stock_only_workflows"])


if __name__ == "__main__":
    unittest.main()
