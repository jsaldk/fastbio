"""Offline stock / openmm-opt benchmark on the upstream cubic DHFR fixture."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SOURCE = "09db3b44bb7ab9a73e038a75a24c43d6c93ca57f"
FIXTURE_BLOB = "eb4367db4b654f89446bcf0b20cce87ae71950e9"
PME = re.compile(r"openmm-opt: PME, alpha [0-9]+\.[0-9]{5} /nm, mesh [1-9]\d*x[1-9]\d*x[1-9]\d*, float precision")
STEPS = 10000
WARMUP = 2500
SEED = 71


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_binary(plugin, expected):
    digest = sha256(plugin)
    if digest != expected:
        raise RuntimeError("openmm-opt shared library does not match the given SHA-256")
    return digest


def check_fixture(data):
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data, usedforsecurity=False).hexdigest() != FIXTURE_BLOB:
        raise ValueError(f"expected tests/data/5dfr_solv-cube_equil.pdb from {SOURCE}")


def child_env(arm):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("OPENMM_OPT_") and k not in ("PYTHONPATH", "OPENMM_PLUGIN_DIR")}
    # Keep the .pth hook off in every child. Load explicitly after checking the DSO.
    env["OPENMM_OPT_DISABLE"] = "1"
    if arm != "stock":
        env["OPENMM_OPT_ELECTROSTATICS"] = arm
    return env


def check_stderr(arm, output):
    if arm == "pme" and PME.fullmatch(output.removesuffix("\n")):
        return
    if output or arm == "pme":
        raise RuntimeError(f"{arm}: unexpected diagnostic or missing PME banner: {output!r}")


def check_loop(status):
    ok, detail = status
    if not ok:
        raise RuntimeError(f"openmm-opt native loop unavailable: {detail}")


def compare(stock, active):
    for key in ("openmm", "system", "gpu", "atoms"):
        if stock[key] != active[key]:
            raise ValueError(f"mismatched {key}")
    for arm in (stock, active):
        if (arm["atoms"] <= 0 or len(arm["forces"]) != 3 * arm["atoms"]
                or not math.isfinite(arm["energy"]) or not math.isfinite(arm["seconds"])
                or arm["seconds"] <= 0):
            raise ValueError("invalid force dimensions, energy or timing")
    norm = math.hypot(*stock["forces"])
    if not 0 < norm < math.inf:
        raise ValueError("invalid stock forces")
    rel = math.hypot(*(x - y for x, y in zip(active["forces"], stock["forces"]))) / norm
    delta = abs(active["energy"] - stock["energy"]) / stock["atoms"]
    if not 0 < rel < 1e-3 or not delta < 1e-3:
        raise ValueError(f"identical or out-of-range forces/energy: relative RMS {rel}, |dE|/atom {delta}")
    return dict(force_rel_rms=rel, abs_dE_per_atom_kJ_mol=delta,
                speedup=stock["seconds"] / active["seconds"])


def worker(arm, pdb, pin):
    import openmm as mm
    from openmm import app, unit as u

    if getattr(mm, "_openmm_opt_loaded", False):
        raise RuntimeError("unexpected plugin autoload")
    if not mm.version.full_version.startswith("8.4."):
        raise RuntimeError("requires OpenMM 8.4")
    active = arm != "stock"
    binary = None
    if active:
        if importlib.metadata.version("openmm-opt") != "0.1.0":
            raise RuntimeError("expected openmm-opt 0.1.0")
        import openmm_opt as opt
        binary = check_binary(opt.PLUGIN, pin)
        opt.load()
        opt.set_drop_in(True)
        opt.set_electrostatics(arm)
        if not opt.loaded() or opt.get_electrostatics() != arm:
            raise RuntimeError("plugin or electrostatics mismatch")
    elif importlib.util.find_spec("openmm_opt") is not None:
        raise RuntimeError("stock Python must not contain openmm-opt")

    data = Path(pdb).read_bytes()
    check_fixture(data)
    fixture = app.PDBFile(io.StringIO(data.decode("ascii")))
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    system = ff.createSystem(fixture.topology, nonbondedMethod=app.PME,
                             nonbondedCutoff=1.0 * u.nanometer, constraints=app.HBonds,
                             ewaldErrorTolerance=5e-4, hydrogenMass=1.5 * u.amu)
    system_id = hashlib.sha256(mm.XmlSerializer.serialize(system).encode()).hexdigest()
    args = (300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds)
    integrator = (opt.LangevinMiddleIntegrator(*args, tune_list=False) if active
                  else mm.LangevinMiddleIntegrator(*args))
    integrator.setRandomNumberSeed(SEED)
    integrator.setConstraintTolerance(1e-5)
    cuda = mm.Platform.getPlatformByName("CUDA")
    context = mm.Context(system, integrator, cuda,
                         {"Precision": "mixed", "DeterministicForces": "true", "DeviceIndex": "0"})
    if cuda.getPropertyValue(context, "Precision") != "mixed":
        raise RuntimeError("mixed precision unavailable")
    context.setPositions(fixture.positions)
    state = context.getState(getForces=True, getEnergy=True)
    energy_unit = u.kilojoule_per_mole
    forces = state.getForces(asNumpy=True).value_in_unit(energy_unit / u.nanometer)
    context.setVelocitiesToTemperature(300 * u.kelvin, SEED)
    integrator.step(WARMUP)
    context.getState(getEnergy=True)  # synchronize warmup before starting the timer
    if active:
        check_loop(opt.native_loop(context))
    atoms = system.getNumParticles()
    dof = 3 * atoms - system.getNumConstraints() - 3  # CMMotionRemover
    temperatures = []
    start = time.perf_counter()
    for _ in range(STEPS // 500):
        integrator.step(500)
        snapshot = context.getState(getEnergy=True)
        if not math.isfinite(snapshot.getPotentialEnergy().value_in_unit(energy_unit)):
            raise ValueError("nonfinite potential")
        temperatures.append(2 * snapshot.getKineticEnergy().value_in_unit(energy_unit)
                            / (dof * 0.00831446261815324))
    elapsed = time.perf_counter() - start
    if active:
        check_loop(opt.native_loop(context))
    temp = sum(temperatures) / len(temperatures)
    if not 290 < temp < 310:
        raise ValueError(f"invalid mean kinetic temperature {temp} K")
    return dict(openmm=mm.version.full_version, gpu=cuda.getPropertyValue(context, "DeviceName"),
                atoms=atoms, system=system_id, plugin_sha256=binary, native_loop=active,
                forces=forces.ravel().tolist(), energy=state.getPotentialEnergy().value_in_unit(energy_unit),
                seconds=elapsed, ns_per_day=STEPS * 2e-6 * 86400 / elapsed, mean_temperature_K=temp)


def run(args):
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)", device):
        raise ValueError("set CUDA_VISIBLE_DEVICES to one allocated GPU index or UUID")
    if not re.fullmatch("[0-9a-f]{64}", args.opt_sha256):
        raise ValueError("expected lowercase SHA-256")
    check_fixture(args.pdb.read_bytes())
    results = {}
    for arm in ("stock", "pme", "prolate"):
        python = args.stock_python if arm == "stock" else args.opt_python
        cmd = [str(python.absolute()), "-I", str(Path(__file__).absolute()), "--worker",
               arm, str(args.pdb.absolute()), args.opt_sha256]
        start = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=child_env(arm))
        if proc.returncode:
            raise RuntimeError(f"{arm} child failed ({proc.returncode}): {proc.stderr}")
        check_stderr(arm, proc.stderr)
        result = json.loads(proc.stdout)
        if (result["native_loop"] is not (arm != "stock")
                or result["plugin_sha256"] != (None if arm == "stock" else args.opt_sha256)):
            raise RuntimeError(f"{arm} activation or pin mismatch")
        result.update(process_seconds=time.perf_counter() - start, stderr=proc.stderr)
        if arm != "stock":
            result.update(compare(results["stock"], result))
        results[arm] = result
    for result in results.values():
        del result["forces"]
        result["initial_potential_kJ_mol"] = result.pop("energy")
    return dict(upstream_fixture_revision=SOURCE, fixture_git_blob=FIXTURE_BLOB,
                seed=SEED, warmup_steps=WARMUP, steps=STEPS, precision="mixed",
                results=results, automatic_promotion=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-python", type=Path, required=True)
    parser.add_argument("--opt-python", type=Path, required=True)
    parser.add_argument("--opt-sha256", required=True, help="trusted SHA-256 of libOpenMMOpt.so")
    parser.add_argument("--pdb", type=Path, required=True, help="upstream cubic DHFR fixture")
    print(json.dumps(run(parser.parse_args()), allow_nan=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"] and len(sys.argv) == 5 and sys.argv[2] in ("stock", "pme", "prolate"):
        print(json.dumps(worker(*sys.argv[2:]), allow_nan=False))
    else:
        main()
