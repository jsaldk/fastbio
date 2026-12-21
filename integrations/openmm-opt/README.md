# Compare stock OpenMM and openmm-opt on CUDA

This optional integration times one public cubic DHFR benchmark in three
fresh processes. Stock OpenMM is the control. The other processes use the
[openmm-opt 0.1.0](https://github.com/gelnesr/openmm-opt/tree/09db3b44bb7ab9a73e038a75a24c43d6c93ca57f)
graph integrator with either PME or prolate electrostatics. Prolate changes
the split of the Ewald sum. Compare its accuracy separately.

The probe does not install anything, fetch inputs, submit jobs or change the
FastBio build. It is an external plugin benchmark, outside the native tool list.
No FastBio speed or qualification result is claimed.

## Run locally

Use Python 3.11+ for the driver and both interpreters. Prepare two trusted
environments with identical OpenMM 8.4 builds, CUDA and NumPy. Keep stock
free of openmm-opt. Use the existing isolated plugin install or build **only
inside the separate environment** from the pinned upstream tree with its
[build prerequisites](https://github.com/gelnesr/openmm-opt/blob/09db3b44bb7ab9a73e038a75a24c43d6c93ca57f/docs/install.md)
already available. The plugin installs a Python startup hook. Never install
it into the default OpenMM environment.

From the FastBio checkout, set the following variables to local values.

- `SRC` points at the upstream checkout at revision `09db3b44bb7ab9a73e038a75a24c43d6c93ca57f`.
- `STOCK_PYTHON` and `OPT_PYTHON` are the two interpreter paths. Preserve their virtual environment symlinks.
- `OPT_SHA256` is the lowercase digest of `libOpenMMOpt.so` from the trusted build record.
- `CUDA_VISIBLE_DEVICES` must select one allocated GPU. The probe uses its logical device 0.

```bash
python3 integrations/openmm-opt/probe.py \
  --stock-python "$STOCK_PYTHON" --opt-python "$OPT_PYTHON" \
  --opt-sha256 "$OPT_SHA256" \
  --pdb "$SRC/tests/data/5dfr_solv-cube_equil.pdb" > comparison.json
```

The driver checks the fixture Git blob ID and disables autoload before each
child starts. Optimized children verify the plugin binary before loading it
and require a native loop after warmup and measurement. Fallback, unexpected
stderr, a missing mixed-precision PME banner, mismatched serialized systems,
different OpenMM builds or an invalid comparison exit nonzero. Discard the
output on failure. The pin identifies a local build and must come from its
own build record.

## Interpret the result

- AMBER14/TIP3P, PME cutoff 1.0 nm, tolerance 5e-4, HBonds, 1.5 amu hydrogen
  mass, NVT at 300 K, friction 1/ps, 2 fs steps, mixed precision, deterministic
  forces, seed 71 and no pair-list tuning. Only the pinned untethered cubic
  fixture is accepted. Leave tethered and triclinic double-precision work on stock.
- The smoke checks require a nonzero fixed-coordinate relative force RMS
  below 0.001, absolute energy difference below 0.001 kJ/mol per atom and
  mean kinetic temperature between 290 and 310 K. Equal forces trigger a
  fallback review. These bounds do not establish trajectory or ensemble equivalence.
- `seconds` measures 10,000 steps after 2,500 warmup steps, including an
  energy read every 500 steps. `speedup` divides stock time by the arm's
  time. `process_seconds` includes startup, setup, warmup and data transfer.
  Repeat on the same idle GPU and review independent trajectories before
  drawing performance or scientific conclusions. No automatic promotion.

CPU-only contract tests require no OpenMM install.

```bash
python3 -m unittest discover -s integrations/openmm-opt -v
```

Credit to Gina El Nesr for openmm-opt, Sergey Ovchinnikov for the underlying
colabfold-cuda engine and the OpenMM project for OpenMM and the DHFR fixture.
Keep the [upstream license and third-party notices](https://github.com/gelnesr/openmm-opt/blob/09db3b44bb7ab9a73e038a75a24c43d6c93ca57f/LICENSE)
with your installation. No upstream source, binaries or fixture are bundled.
