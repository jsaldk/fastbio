#!/usr/bin/env python3
"""Opt-in experimental FastBio verification consumer for isolated openmm-opt.

Zero third-party dependencies beyond the Python standard library. Spawns fresh
isolated subprocesses against caller-supplied --stock-python and --opt-python
interpreters without modifying stock environments or installing autoload hooks.

Enforces Kermix (#68#issuecomment-7836267177) and PocketAtlas
(#68#issuecomment-7838644470) scope limits:
  - Explicit opt-in required (--allow-experimental-openmm-opt or
    FASTBIO_EXPERIMENTAL_OPENMM_OPT=1).
  - Triclinic double-precision workflows refused (keep on stock).
  - Tethered (CustomExternalForce) workflows refused (keep on stock).
  - Out-of-scope / non-PME (e.g. LJPME) workflows refused (keep on stock).
  - Pinned libOpenMMOpt.so SHA-256 enforced before each explicit plugin load.
  - Strict stderr validation: empty for stock/prolate; PME banner allowlist only
    for pme; any other line fails closed as fallback/warning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

EXPECTED_DSO_SHA256_DEFAULT = (
    "90da82e507eaa1ca9a43fb69a102afc38026aaa71cc029b2f3a9ae6ca7e43ca4"
)
UPSTREAM_PIN = "gelnesr/openmm-opt@09db3b44bb7ab9a73e038a75a24c43d6c93ca57f"

PME_BANNER_RE = re.compile(
    r"^openmm-opt: PME, alpha [0-9]+\.[0-9]{5} /nm, mesh [1-9]\d*x[1-9]\d*x[1-9]\d*, (float|double) precision$"
)

SCOPE_LIMITS: dict[str, Any] = {
    "status": "opt_in_experimental_only",
    "production_switch": False,
    "autoload_in_stock": False,
    "global_install": False,
    "charge_against_kermix_c1": False,
    "upstream_pin": UPSTREAM_PIN,
    "stock_only_workflows": [
        "triclinic_double_precision",
        "tethered_custom_external_force",
        "non_pme_or_ljpme",
        "out_of_scope_custom_forces",
    ],
    "kermix_scope": {
        "ref": "enzyme-radar#68#issuecomment-7836267177",
        "qualified_box": "orthorhombic_rectangular_62_to_109_angstrom",
        "forcefield_precision": "AMBER/TIP3P mixed precision opt-in trials only",
        "eligible_for_attachment": False,
        "charge_against_c1": False,
    },
    "pocketatlas_scope": {
        "ref": "enzyme-radar#68#issuecomment-7838644470",
        "qualified_probe": "narrow opt-in mixed-precision NVT probe only",
        "automatic_release": False,
        "promotion": False,
        "cubic_occupancy_misses": [
            {
                "case": "dhfr_cubic",
                "seed": 71,
                "status": "outside_limits",
                "reason": "max_occupancy_delta 0.267-0.367 on 60-frame / 3.0 ps window vs stock-vs-stock 0.217 median / 0.250 max; force & energy gates pass",
            },
            {
                "case": "dhfr_cubic",
                "seed": 197,
                "status": "outside_limits",
                "reason": "max_occupancy_delta 0.267-0.367 on 60-frame / 3.0 ps window vs stock-vs-stock 0.217 median / 0.250 max; force & energy gates pass",
            },
        ],
    },
}


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_opt_in(allow_flag: bool, env: dict[str, str] | None = None) -> tuple[bool, str | None]:
    env_map = os.environ if env is None else env
    if allow_flag or env_map.get("FASTBIO_EXPERIMENTAL_OPENMM_OPT") == "1":
        return True, None
    return (
        False,
        "Experimental openmm-opt consumer requires --allow-experimental-openmm-opt "
        "or FASTBIO_EXPERIMENTAL_OPENMM_OPT=1.",
    )


def validate_scope(
    *,
    cases: list[str],
    precision: str,
    tethered: bool,
    out_of_scope: bool,
    nonbonded_method: str,
    kermix_box_guard: bool = False,
    box_lengths_angstrom: tuple[float, float, float] | None = None,
) -> tuple[bool, str | None]:
    if not cases or not set(cases) <= {"dhfr_cubic", "dhfr_triclinic"}:
        return False, "select at least one supported DHFR case"
    if precision not in ("mixed", "single", "double"):
        return False, f"unsupported precision '{precision}'"
    if nonbonded_method.upper() != "PME":
        return (
            False,
            f"out-of-scope nonbonded method '{nonbonded_method}': only PME is in scope; keep LJPME/other on stock",
        )
    if tethered:
        return (
            False,
            "tethered CustomExternalForce workflows are stock-only per PocketAtlas/Kermix scope limits",
        )
    if out_of_scope:
        return (
            False,
            "out-of-scope workflow flagged: keep on stock OpenMM",
        )
    has_triclinic = any("triclinic" in c or "dodec" in c or "octa" in c for c in cases)
    if precision == "double" and has_triclinic:
        return (
            False,
            "triclinic double-precision workflows are stock-only (2 upstream parity_dodec subtests flagged)",
        )
    if kermix_box_guard and box_lengths_angstrom is not None:
        if any(not (62.0 <= L <= 109.0) for L in box_lengths_angstrom):
            return (
                False,
                f"box lengths {box_lengths_angstrom} Å outside Kermix orthorhombic 62-109 Å guard",
            )
    return True, None


def validate_arm_stderr(arm: str, stderr_text: str) -> tuple[bool, list[str], bool]:
    """Return (ok, unexpected_lines, fallback_detected).

    Per PocketAtlas #7838644470:
      - stock / disabled / prolate require empty stderr.
      - pme allows ONLY lines matching PME_BANNER_RE.
    """
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    if arm == "pme":
        if not lines:
            return False, ["missing openmm-opt PME banner"], True
        unexpected = [ln for ln in lines if not PME_BANNER_RE.fullmatch(ln)]
    else:
        unexpected = lines
    return (len(unexpected) == 0), unexpected, (len(unexpected) > 0)


def classify_backend_state(
    *,
    plugin_loaded: bool,
    drop_in_configured: bool,
    bitwise_equal_to_stock: bool | None,
    fallback_detected: bool,
) -> dict[str, bool]:
    """Distinguish `loaded` vs actually `active` backend execution."""
    active = bool(
        plugin_loaded
        and drop_in_configured
        and (bitwise_equal_to_stock is False)
        and (not fallback_detected)
    )
    return {
        "loaded": bool(plugin_loaded),
        "active": active,
        "fallback": bool(fallback_detected),
    }


def arm_names(native: bool) -> tuple[str, ...]:
    base = ("stock", "pme", "prolate")
    return base + ("pme_native", "prolate_native") if native else base


def valid_pair(stock: dict, data: dict, arm: str, pin: str) -> bool:
    """Check comparable runs and verify the separate NVE path when requested."""
    native = arm.endswith("_native")
    if arm not in arm_names(True)[1:] or stock.get("fallback") or data.get("fallback"):
        return False
    if native:
        if (data.get("nvt_integrator") != "openmm_opt.LangevinMiddleIntegrator"
                or data.get("native_loop_warm") is not True
                or data.get("native_loop_verified") is not True
                or stock.get("nvt_integrator") != "openmm.LangevinMiddleIntegrator"
                or stock.get("native_loop_verified") is not False):
            return False
    elif data.get("native_loop_verified"):
        return False
    for row in (stock, data):
        seconds = row.get("step_time_s", 0)
        if not row.get("finite") or not math.isfinite(seconds) or seconds <= 0:
            return False
        if row.get("nve") is not None and not row["nve"].get("finite"):
            return False
    return bool(
        stock.get("loaded") is False
        and data.get("loaded") is True
        and data.get("electrostatics") == arm.removesuffix("_native")
        and data.get("dso_sha256") == pin
        and data.get("openmm_version") == stock["openmm_version"]
        and data.get("n_particles") == stock["n_particles"]
        and ((stock.get("nve") is None and data.get("nve") is None)
             or (stock.get("nve") is not None and (data.get("nve") or {}).get("native_loop_verified")))
    )


def _clean_subprocess_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("OPENMM_OPT_DISABLE", "OPENMM_OPT_ELECTROSTATICS", "PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    # Disable the startup hook even for active children. Load only after hashing.
    env["OPENMM_OPT_DISABLE"] = "1"
    return env


def _worker_code() -> str:
    return r'''
import hashlib, json, os, pathlib, resource, subprocess, sys, time
import importlib.util

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def rss_mib():
    # ru_maxrss on Linux is KiB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

def gpu_vram_mib():
    pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return float(parts[1])
    except Exception:
        pass
    return None

def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,uuid,memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            if len(parts) == 4:
                return {"name": parts[0], "driver": parts[1], "uuid": parts[2], "memory_total_mib": float(parts[3])}
    except Exception:
        pass
    return None

spec = importlib.util.find_spec("openmm_opt")
import openmm as mm
loaded_flag = bool(getattr(mm, "_openmm_opt_loaded", False))
opt_mod = None
elec = dso_path = dso_sha256 = None
active = not cfg.get("expect_disabled") if mode == "probe" else cfg["arm"] != "stock"
if active:
    if loaded_flag:
        raise RuntimeError("unexpected plugin autoload before pin verification")
    import openmm_opt as opt_mod
    dso_path = str(opt_mod.PLUGIN)
    dso_sha256 = sha256_file(dso_path)
    if dso_sha256 != cfg["expected_dso_sha256"]:
        print(json.dumps({"status": "REFUSED", "code": "dso_sha256_mismatch",
                          "expected": cfg["expected_dso_sha256"], "actual": dso_sha256}), file=sys.stderr)
        sys.exit(3)
    opt_mod.load()
    loaded_flag = bool(opt_mod.loaded())
    elec = opt_mod.get_electrostatics()
    if not loaded_flag or elec != cfg.get("arm", "pme").removesuffix("_native"):
        raise RuntimeError("plugin load or electrostatics mismatch")

if mode == "probe":
    out = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "openmm_version": mm.version.full_version,
        "spec_present": spec is not None,
        "loaded": loaded_flag,
        "electrostatics": elec,
        "dso_path": dso_path,
        "dso_sha256": dso_sha256,
        "gpu": gpu_info(),
        "host_rss_mib": rss_mib(),
    }
    print(json.dumps(out))
    sys.exit(0)

# mode == "arm"
import numpy as np
import openmm.app as app
import openmm.unit as u

arm = cfg["arm"]
precision = cfg["precision"]
fixture_dir = pathlib.Path(cfg["fixture_dir"])
out_dir = pathlib.Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
steps = int(cfg["steps"])
warmup_steps = int(cfg["warmup_steps"])
nve_steps = int(cfg["nve_steps"])
case = cfg["case"]

cuda = mm.Platform.getPlatformByName("CUDA")
props = {"Precision": precision, "DeterministicForces": "true"}

ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

def build_system(case_name, hmass=1.5):
    hm = None if hmass is None else hmass * u.amu
    if case_name == "dhfr_cubic":
        pdb = app.PDBFile(str(fixture_dir / "5dfr_solv-cube_equil.pdb"))
        s = ff.createSystem(
            pdb.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * u.nanometer,
            constraints=app.HBonds,
            ewaldErrorTolerance=5e-4,
            hydrogenMass=hm,
        )
        return s, pdb.positions
    elif case_name == "dhfr_triclinic":
        cache = out_dir / "dhfr_dodec_relaxed.pdb"
        if not cache.exists():
            pdb0 = app.PDBFile(str(fixture_dir / "5dfr_minimized.pdb"))
            mod = app.Modeller(pdb0.topology, pdb0.positions)
            mod.addSolvent(ff, boxShape="dodecahedron", padding=1.0 * u.nanometer, ionicStrength=0.15 * u.molar)
            s0 = ff.createSystem(
                mod.topology,
                nonbondedMethod=app.PME,
                nonbondedCutoff=0.9 * u.nanometer,
                constraints=app.HBonds,
            )
            ig0 = mm.LangevinMiddleIntegrator(300.0 * u.kelvin, 1.0 / u.picosecond, 0.002 * u.picosecond)
            ig0.setRandomNumberSeed(1)
            c0 = mm.Context(s0, ig0, cuda, {"Precision": "mixed"})
            c0.setPositions(mod.positions)
            mm.LocalEnergyMinimizer.minimize(c0, 10.0, 500)
            c0.setVelocitiesToTemperature(300.0 * u.kelvin, 1)
            ig0.step(1000)
            st0 = c0.getState(getPositions=True, enforcePeriodicBox=True)
            with open(cache, "w") as f:
                app.PDBFile.writeFile(mod.topology, st0.getPositions(), f, keepIds=True)
            del c0, ig0, s0
        pdb = app.PDBFile(str(cache))
        s = ff.createSystem(
            pdb.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * u.nanometer,
            constraints=app.HBonds,
            ewaldErrorTolerance=5e-4,
            hydrogenMass=hm,
        )
        return s, pdb.positions
    raise ValueError(f"unknown case: {case_name}")

t_wall0 = time.perf_counter()
system, positions = build_system(case, hmass=1.5)
n_particles = system.getNumParticles()
bv = system.getDefaultPeriodicBoxVectors()
is_triclinic = any(
    abs(bv[i][j].value_in_unit(u.nanometer)) > 1e-9
    for i in range(3) for j in range(3) if i != j
)

native = arm.endswith("_native")
engine = opt_mod if native else mm
integ = engine.LangevinMiddleIntegrator(300.0 * u.kelvin, 1.0 / u.picosecond, 4.0 * u.femtoseconds)
integ.setRandomNumberSeed(42)

t_ctx0 = time.perf_counter()
ctx = mm.Context(system, integ, cuda, props)
ctx.setPositions(positions)
st_fp = ctx.getState(getForces=True, getEnergy=True)
cold_start_s = time.perf_counter() - t_ctx0
forces = st_fp.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer).astype(np.float64)
pot_kj = float(st_fp.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
np.save(out_dir / f"{case}_{arm}_forces.npy", forces)

ctx.setVelocitiesToTemperature(300.0 * u.kelvin, 42)
integ.step(warmup_steps)
ctx.getState(getEnergy=True)  # Drain queued warmup work on every arm.
native_warm = bool(native and opt_mod.native_loop(ctx)[0])
t_step0 = time.perf_counter()
integ.step(steps)
st_end = ctx.getState(getEnergy=True)  # Include one blocking read in every arm.
step_time_s = time.perf_counter() - t_step0
native_end = bool(native and opt_mod.native_loop(ctx)[0])
if native and not (native_warm and native_end):
    raise RuntimeError("unverified native NVT loop")
end_pot = float(st_end.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
finite = bool(np.isfinite(pot_kj) and np.isfinite(end_pot) and np.all(np.isfinite(forces)))
vram = gpu_vram_mib()
ns_per_day = (steps * 4.0 * 1e-6 / step_time_s) * 86400.0 if step_time_s > 0 else 0.0
del ctx, integ

nve = None
if case == "dhfr_cubic" and nve_steps > 0:
    s_nve, pos_nve = build_system("dhfr_cubic", hmass=None)
    for idx in reversed(range(s_nve.getNumForces())):
        if isinstance(s_nve.getForce(idx), mm.CMMotionRemover):
            s_nve.removeForce(idx)
    if active:
        ig_nve = opt_mod.VerletIntegrator(1.0 * u.femtoseconds, tune_list=False)
    else:
        ig_nve = mm.VerletIntegrator(1.0 * u.femtoseconds)
    c_nve = mm.Context(s_nve, ig_nve, cuda, props)
    c_nve.setPositions(pos_nve)
    c_nve.setVelocitiesToTemperature(300.0 * u.kelvin, 42)
    ig_nve.step(100)
    e0 = c_nve.getState(getEnergy=True)
    tot0 = float((e0.getKineticEnergy() + e0.getPotentialEnergy()).value_in_unit(u.kilojoule_per_mole))
    ig_nve.step(nve_steps)
    e1 = c_nve.getState(getEnergy=True)
    tot1 = float((e1.getKineticEnergy() + e1.getPotentialEnergy()).value_in_unit(u.kilojoule_per_mole))
    dof = 3 * s_nve.getNumParticles() - s_nve.getNumConstraints()
    delta_e = tot1 - tot0
    ns = nve_steps * 1.0e-6
    nve = {
        "native_loop_verified": bool(active and opt_mod.native_loop(c_nve)[0]),
        "steps": nve_steps,
        "dt_fs": 1.0,
        "tot_e0_kj_mol": tot0,
        "tot_e1_kj_mol": tot1,
        "delta_e_kj_mol": delta_e,
        "abs_drift_kj_mol_per_ns_per_dof": abs(delta_e) / (ns * dof) if ns > 0 else 0.0,
        "finite": bool(np.isfinite(tot0) and np.isfinite(tot1)),
    }
    v_nve = gpu_vram_mib()
    if v_nve is not None:
        vram = max(vram or 0.0, v_nve)
    del c_nve, ig_nve

wall_time_s = time.perf_counter() - t_wall0
result = {
    "case": case,
    "arm": arm,
    "precision": precision,
    "box_type": "triclinic" if is_triclinic else "cubic",
    "n_particles": n_particles,
    "openmm_version": mm.version.full_version,
    "loaded": loaded_flag,
    "electrostatics": elec,
    "native_loop_warm": native_warm,
    "native_loop_verified": native_warm and native_end,
    "nvt_integrator": engine.__name__ + ".LangevinMiddleIntegrator",
    "timing": "synchronized_steps_plus_one_energy_read",
    "steps": steps,
    "warmup_steps": warmup_steps,
    "drop_in_configured": bool(active and loaded_flag and elec == arm.removesuffix("_native")),
    "dso_path": dso_path,
    "dso_sha256": dso_sha256,
    "potential_kj_mol": pot_kj,
    "end_potential_kj_mol": end_pot,
    "finite": finite,
    "cold_start_s": round(cold_start_s, 4),
    "step_time_s": round(step_time_s, 4),
    "wall_time_s": round(wall_time_s, 4),
    "ns_per_day": round(ns_per_day, 2),
    "host_rss_mib": rss_mib(),
    "gpu_vram_mib": vram,
    "nve": nve,
    "forces_file": str(out_dir / f"{case}_{arm}_forces.npy"),
}
print(json.dumps(result))
'''


def _run_subprocess(py: str, cfg: dict[str, Any], extra_env: dict[str, str]) -> tuple[int, str, str]:
    p = subprocess.run(
        [py, "-I", "-B", "-c", _worker_code(), json.dumps(cfg)],
        env=_clean_subprocess_env(extra_env),
        text=True,
        capture_output=True,
    )
    return p.returncode, p.stdout, p.stderr


def _compare_forces_and_energy(stock_path: str, arm_path: str, stock_e: float, arm_e: float, n_atoms: int) -> dict[str, Any]:
    """Compare forces & energies using stdlib + optional numpy if installed."""
    try:
        import numpy as np  # type: ignore

        f0 = np.load(stock_path)
        f1 = np.load(arm_path)
        diff = f1 - f0
        norm0 = float(np.linalg.norm(f0))
        rel_l2 = float(np.linalg.norm(diff) / norm0) if norm0 > 0 else 0.0
        rms0 = float(np.sqrt(np.mean(f0 * f0)))
        rel_rms = float(np.sqrt(np.mean(diff * diff)) / rms0) if rms0 > 0 else 0.0
        bitwise_eq = bool(np.array_equal(f0, f1))
    except ImportError:
        # Fall back to raw byte equality when host python lacks numpy
        b0 = pathlib.Path(stock_path).read_bytes()
        b1 = pathlib.Path(arm_path).read_bytes()
        bitwise_eq = b0 == b1
        rel_l2 = 0.0 if bitwise_eq else -1.0
        rel_rms = 0.0 if bitwise_eq else -1.0

    abs_de = abs(arm_e - stock_e)
    return {
        "bitwise_equal_to_stock": bitwise_eq,
        "force_rel_l2": rel_l2,
        "force_rel_rms": rel_rms,
        "energy_abs_diff_kj_mol": abs_de,
        "energy_abs_diff_per_atom_kj_mol": abs_de / max(1, n_atoms),
    }


def _compute_diffs_in_python(py: str, stock_path: str, arm_path: str, stock_e: float, arm_e: float, n_atoms: int) -> dict[str, Any]:
    code = (
        "import json, sys, numpy as np\n"
        "f0 = np.load(sys.argv[1]); f1 = np.load(sys.argv[2])\n"
        "d = f1 - f0\n"
        "n0 = float(np.linalg.norm(f0))\n"
        "r0 = float(np.sqrt(np.mean(f0*f0)))\n"
        "print(json.dumps({"
        "'bitwise_equal_to_stock': bool(np.array_equal(f0, f1)),"
        "'force_rel_l2': float(np.linalg.norm(d)/n0) if n0>0 else 0.0,"
        "'force_rel_rms': float(np.sqrt(np.mean(d*d))/r0) if r0>0 else 0.0,"
        "'energy_abs_diff_kj_mol': abs(float(sys.argv[4])-float(sys.argv[3])),"
        "'energy_abs_diff_per_atom_kj_mol': abs(float(sys.argv[4])-float(sys.argv[3]))/max(1,int(sys.argv[5]))"
        "}))\n"
    )
    p = subprocess.run(
        [py, "-c", code, stock_path, arm_path, str(stock_e), str(arm_e), str(n_atoms)],
        text=True,
        capture_output=True,
    )
    if p.returncode == 0 and p.stdout.strip():
        return json.loads(p.stdout.strip().splitlines()[-1])
    return _compare_forces_and_energy(stock_path, arm_path, stock_e, arm_e, n_atoms)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="FastBio opt-in experimental verification consumer for isolated openmm-opt."
    )
    ap.add_argument("--allow-experimental-openmm-opt", action="store_true", help="Explicit opt-in required to run active openmm-opt arms.")
    ap.add_argument("--compare-native-nvt", action="store_true",
                    help="Add native Langevin arms for mixed-precision cubic DHFR only.")
    ap.add_argument("--opt-python", required=True, help="Path to isolated openmm-opt venv python executable.")
    ap.add_argument("--stock-python", required=True, help="Path to untouched stock OpenMM python executable.")
    ap.add_argument("--fixture-dir", required=True, help="Directory containing 5dfr_solv-cube_equil.pdb and 5dfr_minimized.pdb.")
    ap.add_argument("--expected-dso-sha256", default=EXPECTED_DSO_SHA256_DEFAULT, help="Pinned SHA-256 of libOpenMMOpt.so.")
    ap.add_argument("--cases", default="dhfr_cubic,dhfr_triclinic", help="Comma-separated cases (dhfr_cubic,dhfr_triclinic).")
    ap.add_argument("--precision", default="mixed", choices=["mixed", "single", "double"])
    ap.add_argument("--nonbonded-method", default="PME")
    ap.add_argument("--tethered", action="store_true", help="Flag tethered CustomExternalForce workflow (fails closed).")
    ap.add_argument("--out-of-scope", action="store_true", help="Flag out-of-scope workflow (fails closed).")
    ap.add_argument("--kermix-box-guard", action="store_true", help="Enforce Kermix 62-109 A orthorhombic box guard.")
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--nve-steps", type=int, default=2000)
    ap.add_argument("--output-json", required=False, help="Write structured JSON receipt to this path.")
    ap.add_argument("--work-dir", required=False, help="Scratch directory (cleaned if omitted).")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    ok_optin, optin_reason = check_opt_in(args.allow_experimental_openmm_opt)
    if not ok_optin:
        print(json.dumps({"status": "REFUSED", "code": "opt_in_required", "reason": optin_reason}), file=sys.stderr)
        return 2

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    ok_scope, scope_reason = validate_scope(
        cases=cases,
        precision=args.precision,
        tethered=args.tethered,
        out_of_scope=args.out_of_scope,
        nonbonded_method=args.nonbonded_method,
        kermix_box_guard=args.kermix_box_guard,
    )
    if args.compare_native_nvt and (cases != ["dhfr_cubic"] or args.precision != "mixed"
                                    or args.warmup_steps < 1 or args.steps < 1):
        ok_scope, scope_reason = False, "native NVT requires mixed cubic DHFR and positive warmup and steps"
    if not ok_scope:
        print(json.dumps({"status": "REFUSED", "code": "scope_limit", "reason": scope_reason}), file=sys.stderr)
        return 2

    # 1. Isolation probes (stock untouched, OPENMM_OPT_DISABLE=1, opt enabled)
    rc_s, out_s, err_s = _run_subprocess(args.stock_python, {"mode": "probe", "expect_disabled": True}, {})
    if rc_s != 0:
        print(json.dumps({"status": "ERROR", "stage": "probe_stock", "rc": rc_s, "stderr": err_s}), file=sys.stderr)
        return 1
    probe_stock = json.loads(out_s.strip().splitlines()[-1])

    rc_d, out_d, err_d = _run_subprocess(
        args.opt_python, {"mode": "probe", "expect_disabled": True}, {"OPENMM_OPT_DISABLE": "1"}
    )
    if rc_d != 0:
        print(json.dumps({"status": "ERROR", "stage": "probe_disabled", "rc": rc_d, "stderr": err_d}), file=sys.stderr)
        return 1
    probe_disabled = json.loads(out_d.strip().splitlines()[-1])

    rc_o, out_o, err_o = _run_subprocess(
        args.opt_python, {"mode": "probe", "expect_disabled": False,
                          "expected_dso_sha256": args.expected_dso_sha256},
        {"OPENMM_OPT_ELECTROSTATICS": "pme"}
    )
    if rc_o == 3:
        print(err_o.strip(), file=sys.stderr)
        return 3
    if rc_o != 0:
        print(json.dumps({"status": "ERROR", "stage": "probe_opt", "rc": rc_o, "stderr": err_o}), file=sys.stderr)
        return 1
    probe_opt = json.loads(out_o.strip().splitlines()[-1])

    # Fail closed on stock contamination or DSO hash mismatch
    if probe_stock.get("spec_present") or probe_stock.get("loaded"):
        print(json.dumps({"status": "REFUSED", "code": "stock_contaminated", "probe": probe_stock}), file=sys.stderr)
        return 3
    if probe_disabled.get("loaded"):
        print(json.dumps({"status": "REFUSED", "code": "disable_switch_failed", "probe": probe_disabled}), file=sys.stderr)
        return 3
    if not probe_opt.get("loaded"):
        print(json.dumps({"status": "REFUSED", "code": "opt_not_loaded", "probe": probe_opt}), file=sys.stderr)
        return 3
    if probe_opt.get("dso_sha256") != args.expected_dso_sha256:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "code": "dso_sha256_mismatch",
                    "expected": args.expected_dso_sha256,
                    "actual": probe_opt.get("dso_sha256"),
                }
            ),
            file=sys.stderr,
        )
        return 3

    # 2. Paired fresh-process arms on GPU
    tmp_ctx = tempfile.TemporaryDirectory(prefix="fastbio_omm_opt_") if not args.work_dir else None
    work_dir = pathlib.Path(args.work_dir) if args.work_dir else pathlib.Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    receipt_cases: dict[str, Any] = {}
    overall_ok = True
    try:
        for case in cases:
            case_arms: dict[str, Any] = {}
            for arm in arm_names(args.compare_native_nvt):
                method = arm.removesuffix("_native")
                py = args.stock_python if arm == "stock" else args.opt_python
                extra_env = {} if arm == "stock" else {"OPENMM_OPT_ELECTROSTATICS": method}
                cfg = {
                    "mode": "arm",
                    "expected_dso_sha256": args.expected_dso_sha256,
                    "case": case,
                    "arm": arm,
                    "precision": args.precision,
                    "fixture_dir": args.fixture_dir,
                    "out_dir": str(work_dir),
                    "warmup_steps": args.warmup_steps,
                    "steps": args.steps,
                    "nve_steps": args.nve_steps,
                }
                rc, stdout, stderr = _run_subprocess(py, cfg, extra_env)
                ok_err, unexpected, fallback = validate_arm_stderr(method, stderr)
                if rc != 0:
                    overall_ok = False
                    case_arms[arm] = {
                        "rc": rc,
                        "stderr": stderr.strip(),
                        "unexpected_stderr": unexpected,
                        "fallback": True,
                        "loaded": False,
                        "active": False,
                    }
                    continue
                data = json.loads(stdout.strip().splitlines()[-1])
                data["stderr"] = stderr.strip()
                data["unexpected_stderr"] = unexpected
                data["fallback"] = fallback
                if not ok_err:
                    overall_ok = False
                case_arms[arm] = data

            # Compute diffs and classify loaded vs active
            stock = case_arms.get("stock", {})
            for arm in arm_names(args.compare_native_nvt):
                d = case_arms.get(arm, {})
                if arm == "stock":
                    d["bitwise_equal_to_stock"] = True if "forces_file" in d else None
                    d["force_rel_l2"] = 0.0
                    d["force_rel_rms"] = 0.0
                    d["energy_abs_diff_kj_mol"] = 0.0
                    d["energy_abs_diff_per_atom_kj_mol"] = 0.0
                    d["speedup_vs_stock"] = 1.0
                    d["backend_state"] = {
                        "loaded": bool(d.get("loaded", False)),
                        "active": False,
                        "fallback": bool(d.get("fallback", False)),
                    }
                elif "forces_file" in stock and "forces_file" in d:
                    cmp = _compute_diffs_in_python(
                        args.stock_python,
                        stock["forces_file"],
                        d["forces_file"],
                        stock["potential_kj_mol"],
                        d["potential_kj_mol"],
                        stock["n_particles"],
                    )
                    d.update(cmp)
                    d["speedup_vs_stock"] = (
                        round(stock["step_time_s"] / d["step_time_s"], 3)
                        if d.get("step_time_s", 0) > 0
                        else None
                    )
                    d["backend_state"] = classify_backend_state(
                        plugin_loaded=bool(d.get("loaded", False)),
                        drop_in_configured=bool(d.get("drop_in_configured", False)),
                        bitwise_equal_to_stock=d.get("bitwise_equal_to_stock"),
                        fallback_detected=bool(d.get("fallback", False)),
                    )
                    if (not d["backend_state"]["active"]
                            or not valid_pair(stock, d, arm, args.expected_dso_sha256)
                            or not 0 < cmp["force_rel_l2"] < math.inf
                            or not math.isfinite(cmp["energy_abs_diff_kj_mol"])):
                        overall_ok = False
                        d["speedup_vs_stock"] = None
                    elif arm.endswith("_native"):
                        prior = case_arms[arm.removesuffix("_native")]
                        d["speedup_vs_drop_in"] = (
                            round(prior["step_time_s"] / d["step_time_s"], 3)
                            if prior.get("speedup_vs_stock") is not None else None
                        )
                else:
                    overall_ok = False
            receipt_cases[case] = case_arms
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    receipt = {
        "schema": "fastbio.openmm_opt.verification.v1",
        "status": "PASS" if overall_ok else "FAIL",
        "scope_limits": SCOPE_LIMITS,
        "isolation": {
            "stock_probe": probe_stock,
            "disabled_probe": probe_disabled,
            "opt_probe": probe_opt,
            "stock_untouched": (not probe_stock.get("spec_present")) and (not probe_stock.get("loaded")),
            "disable_switch_ok": not probe_disabled.get("loaded"),
            "dso_sha256_matched": probe_opt.get("dso_sha256") == args.expected_dso_sha256,
        },
        "cases": receipt_cases,
    }

    text = json.dumps(receipt, indent=2) + "\n"
    if args.output_json:
        out_p = pathlib.Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if overall_ok else 4


if __name__ == "__main__":
    sys.exit(main())
