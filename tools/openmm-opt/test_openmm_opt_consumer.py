#!/usr/bin/env python3
"""Offline stdlib unit tests for FastBio opt-in openmm-opt consumer."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import openmm_opt_consumer as mod  # noqa: E402


class TestOpenMMOptConsumer(unittest.TestCase):
    def test_bad_pin_prevents_load_in_probe_and_active_arm(self) -> None:
        # Run the real child code against small stand-ins. Any load leaves evidence.
        with tempfile.TemporaryDirectory() as work:
            root = pathlib.Path(work)
            dso = root / "libOpenMMOpt.so"
            dso.write_bytes(b"fixture")
            marker = root / "loaded"
            (root / "openmm.py").write_text(
                "import os\n"
                "assert os.environ['OPENMM_OPT_DISABLE'] == '1'\n"
                "class version: full_version = '8.4.0'\n"
            )
            (root / "openmm_opt.py").write_text(
                f"PLUGIN = {str(dso)!r}\n"
                f"def load(): open({str(marker)!r}, 'w').close()\n"
                "def loaded(): return True\n"
                "def get_electrostatics(): return 'pme'\n"
            )
            code = f"import sys; sys.path.insert(0, {work!r})\n" + mod._worker_code()
            with mock.patch.object(mod, "_worker_code", return_value=code):
                for mode in ("probe", "arm"):
                    cfg = {"mode": mode, "arm": "pme", "expected_dso_sha256": "0"*64}
                    rc, out, err = mod._run_subprocess(sys.executable, cfg, {})
                    self.assertEqual(rc, 3, err)
                    self.assertEqual(json.loads(err)["code"], "dso_sha256_mismatch")
                    self.assertFalse(marker.exists())
                cfg.update(mode="probe", expected_dso_sha256=mod.sha256_file(dso))
                rc, out, err = mod._run_subprocess(sys.executable, cfg, {})
                self.assertEqual(rc, 0, err)
                self.assertTrue(marker.exists())
                self.assertTrue(json.loads(out)["loaded"])

    def test_missing_pme_signal_and_malformed_banner(self) -> None:
        for msg in ("", "openmm-opt: PME, alpha ... /nm, mesh 1x2x3, float precision"):
            self.assertFalse(mod.validate_arm_stderr("pme", msg)[0])

    def test_empty_or_unknown_cases_refused(self) -> None:
        for cases in ([], ["unknown"]):
            ok, _ = mod.validate_scope(cases=cases, precision="mixed", tethered=False,
                                       out_of_scope=False, nonbonded_method="PME")
            self.assertFalse(ok)

    def test_drop_in_receipts_require_matched_build_and_valid_measurements(self) -> None:
        pin = mod.EXPECTED_DSO_SHA256_DEFAULT
        stock = dict(openmm_version="8.4.0", finite=True, loaded=False, step_time_s=1,
                     n_particles=3, nve={"finite": True})
        active = dict(stock, loaded=True, dso_sha256=pin, electrostatics="pme",
                      nve={"finite": True, "native_loop_verified": True})
        self.assertTrue(mod.valid_pair(stock, active, "pme", pin))
        for change in (dict(openmm_version="8.4.1"), dict(electrostatics="prolate"),
                       dict(n_particles=4), dict(dso_sha256="bad"), dict(step_time_s=0),
                       dict(nve={"finite": False}), dict(nve={"finite": True, "native_loop_verified": False})):
            with self.subTest(change=change):
                self.assertFalse(mod.valid_pair(stock, dict(active, **change), "pme", pin))
        self.assertFalse(mod.valid_pair(dict(stock, finite=False), active, "pme", pin))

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

    def test_orthorhombic_box_guard(self) -> None:
        ok_in, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
            orthorhombic_box_guard=True,
            box_lengths_angstrom=(66.89, 66.89, 66.89),
        )
        self.assertTrue(ok_in)

        ok_out, _ = mod.validate_scope(
            cases=["dhfr_cubic"],
            precision="mixed",
            tethered=False,
            out_of_scope=False,
            nonbonded_method="PME",
            orthorhombic_box_guard=True,
            box_lengths_angstrom=(55.0, 55.0, 55.0),
        )
        self.assertFalse(ok_out)

    def test_stderr_allowlist_contract(self) -> None:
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
            drop_in_configured=True,
            bitwise_equal_to_stock=True,
            fallback_detected=False,
        )
        self.assertTrue(st1["loaded"])
        self.assertFalse(st1["active"])

        # Loaded, drop-in configured, differs from stock, no fallback => active
        st2 = mod.classify_backend_state(
            plugin_loaded=True,
            drop_in_configured=True,
            bitwise_equal_to_stock=False,
            fallback_detected=False,
        )
        self.assertTrue(st2["loaded"])
        self.assertTrue(st2["active"])
        self.assertFalse(st2["fallback"])

        # Fallback detected => NOT active
        st3 = mod.classify_backend_state(
            plugin_loaded=True,
            drop_in_configured=True,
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
        misses = mod.SCOPE_LIMITS["nvt_occupancy_scope"]["cubic_occupancy_misses"]
        seeds = {m["seed"] for m in misses}
        self.assertEqual(seeds, {71, 197})
        self.assertIn("triclinic_double_precision", mod.SCOPE_LIMITS["stock_only_workflows"])
        self.assertIn("tethered_custom_external_force", mod.SCOPE_LIMITS["stock_only_workflows"])


class NativeNVTTests(unittest.TestCase):
    def test_native_scope(self):
        for args in ([], ["--cases", "dhfr_cubic", "--precision", "double"],
                     ["--cases", "dhfr_cubic", "--warmup-steps", "0"]):
            with redirect_stderr(io.StringIO()), mock.patch.object(mod, "_run_subprocess") as worker:
                rc = mod.main(["--allow-experimental-openmm-opt", "--compare-native-nvt",
                               "--opt-python", "x", "--stock-python", "y", "--fixture-dir", "."] + args)
                self.assertEqual(rc, 2)
                worker.assert_not_called()

    def test_missing_loop_evidence_invalidates_pair_even_with_nve(self):
        stock = dict(openmm_version="8.4", n_particles=10, finite=True, loaded=False,
                     step_time_s=2, nve={"finite": True}, native_loop_verified=False,
                     nvt_integrator="openmm.LangevinMiddleIntegrator")
        trial = dict(stock, loaded=True, dso_sha256="pin", electrostatics="prolate",
                     native_loop_verified=True, native_loop_warm=True,
                     nvt_integrator="openmm_opt.LangevinMiddleIntegrator",
                     nve={"finite": True, "native_loop_verified": True})
        self.assertTrue(mod.valid_pair(stock, trial, "prolate_native", "pin"))
        for bad in [dict(native_loop_verified=False), dict(native_loop_warm=False),
                    dict(nvt_integrator=stock["nvt_integrator"]), dict(fallback=True),
                    dict(electrostatics="pme")]:
            self.assertFalse(mod.valid_pair(stock, {**trial, **bad}, "prolate_native", "pin"))

    def test_worker_timing_and_dispatch(self):
        self.assertEqual(mod.arm_names(False), ("stock", "pme", "prolate"))
        self.assertEqual(mod.arm_names(True)[3:], ("pme_native", "prolate_native"))
        worker = mod._worker_code()
        code = worker[worker.index('native = arm.endswith'):worker.index('end_pot =')]
        events = []
        class Context:
            def __init__(self, *args): pass
            def getState(self, **kw):
                events.append("sync")
                return mock.MagicMock()
            def setPositions(self, *args): pass
            def setVelocitiesToTemperature(self, *args): pass
        for arm in mod.arm_names(True):
            native = arm.endswith("_native")
            for ok in ([True, False] if native else [True]):
                events.clear()
                mm, opt = mock.MagicMock(), mock.MagicMock()
                mm.Context = Context
                opt.native_loop.side_effect = [(True, ""), (ok, "")]
                for engine in (mm, opt):
                    engine.LangevinMiddleIntegrator.return_value.step.side_effect = events.append
                env = dict(mm=mm, opt_mod=opt, arm=arm, steps=20, warmup_steps=2,
                           time=mock.MagicMock(), u=mock.MagicMock(), np=mock.MagicMock(),
                           positions=None, props={}, cuda=None, system=None, case="x", out_dir=pathlib.Path("."))
                if not ok:
                    with self.assertRaises(RuntimeError):
                        exec(code, env)
                    continue
                exec(code, env)
                self.assertEqual(events, ["sync", 2, "sync", 20, "sync"])
                self.assertEqual(opt.LangevinMiddleIntegrator.called, native)
                self.assertEqual(opt.native_loop.call_count, 2 if native else 0)


if __name__ == "__main__":
    unittest.main()
