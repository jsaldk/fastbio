# openmm-opt (Opt-In Experimental Consumer)

> **Original Tool Credit:** This integration is an **opt-in experimental** verification consumer for [`gelnesr/openmm-opt`](https://github.com/gelnesr/openmm-opt) (Gina El Nesr, Coffee-Ware License Rev 1; derived in part from `colabfold-cuda` by Sergey Ovchinnikov, Beer-Ware License Rev 42) running against OpenMM 8.4 and MIT-licensed DHFR (`5dfr`) fixtures. All scientific and kernel credit belongs to the original authors.

**Status: Opt-In Experimental Only** — no global install, no autoload hook in stock environments, no production switch, and no charge against Kermix C1.

## Entry Point

- Wrapper: `wrappers/openmm-opt-verify`
- Module: `tools/openmm-opt/openmm_opt_consumer.py` (stdlib-only Python)
- Unit tests: `tools/openmm-opt/test_openmm_opt_consumer.py`

```bash
wrappers/openmm-opt-verify \
  --allow-experimental-openmm-opt \
  --opt-python /path/to/isolated/openmm-opt/env/bin/python \
  --stock-python /path/to/stock/openmm/env/bin/python \
  --expected-dso-sha256 90da82e507eaa1ca9a43fb69a102afc38026aaa71cc029b2f3a9ae6ca7e43ca4 \
  --fixture-dir /path/to/openmm-opt/tests/data \
  --cases dhfr_cubic,dhfr_triclinic \
  --precision mixed \
  --output-json receipt.json
```

## Guardrails & Scope Limits

1. **Explicit opt-in:** Refuses (`rc=2`) unless `--allow-experimental-openmm-opt` or `FASTBIO_EXPERIMENTAL_OPENMM_OPT=1` is passed.
2. **Stock isolation:** Verifies `find_spec("openmm_opt") is None` on `--stock-python` and `loaded == False` with `OPENMM_OPT_DISABLE=1`.
3. **DSO pin check.** Every child disables the Python startup hook. The active probe and each optimized arm verify the library digest before explicitly loading the plugin. A probe mismatch returns `rc=3`. A changed library in a later arm fails the paired run.
4. **Activation evidence.** The default timed NVT arms use stock `openmm.LangevinMiddleIntegrator`. For optimized arms, `active` indicates a configured force drop-in with different forces from stock and no fallback signal. Their NVT field `native_loop_verified` is false. The separate cubic NVE test uses the plugin Verlet integrator and queries `openmm_opt.native_loop` after stepping. A failed NVE check invalidates the pair.
5. **Stderr checks.** Stock and prolate require empty stderr. PME requires at least one upstream PME banner. Warnings and unexpected lines fail the run.
6. **Stock-only workflows (fail closed):**
   - Triclinic `double`-precision workflows (2 upstream `parity_dodec` subtests flagged)
   - Tethered `CustomExternalForce` workflows
   - Non-PME / `LJPME` and out-of-scope custom-force workflows
7. **Preserved consumer limits:**
   - **Kermix (`enzyme-radar#68#issuecomment-7836267177`):** orthorhombic rectangular `62–109 Å` AMBER/TIP3P mixed-precision opt-in trials only (`eligible_for_attachment=false`, no charge against Kermix C1).
   - **PocketAtlas (`enzyme-radar#68#issuecomment-7838644470`):** narrow opt-in mixed-precision NVT probe only (`automatic_release=false`, `promotion=false`), preserving the **two `dhfr_cubic` occupancy misses** (seeds `71` and `197`: `max_occupancy_delta 0.267–0.367` on a 60-frame / 3.0 ps window vs stock-vs-stock `0.217` median / `0.250` max; force and energy gates pass).

## Matched native NVT comparison

With the same isolated environments and fixtures as above, substitute
`--cases dhfr_cubic --precision mixed --compare-native-nvt --warmup-steps 200 --steps 2000 --nve-steps 2000`
for the case and precision arguments. This adds two fresh processes, `pme_native`
and `prolate_native`, to the three controls. Each keeps the same seed, 4 fs step,
force field, constraints, masses and solver as its drop-in counterpart.
Both must report the plugin's native loop after warmup and at completion.
The loop check alone cannot prove which kernels or graphs ran. Confirm graph
replay separately in a profiler before attributing a speedup to capture.

Each arm now drains warmup work and includes one blocking final energy read
in step time. Compare only within the new run. Report speedup against both
stock and the matching drop-in, with at least three independent repetitions,
and include the separate setup and total wall times. Check drift, force errors,
and the existing occupancy exceptions independently before any consumer use.
This option tests execution, not scientific equivalence.

## Native Verification Receipt

These historical measurements at `c3edba4` cover drop-in NVT stepping.
The original receipt inferred native loop use from the requested electrostatics.
The revised checks need their own CUDA replay. A passing run records activation
and comparable measurements. It does not establish ensemble equivalence.

- **Hardware:** `NVIDIA L4` (`23034 MiB`, driver `620.73.04`, `sm_89`) — `COMPLETED 0:0` (`57 s` elapsed)
- **Pinned build:** `gelnesr/openmm-opt@09db3b44bb7ab9a73e038a75a24c43d6c93ca57f` (`v0.1.0`), `libOpenMMOpt.so` SHA-256 `90da82e507eaa1ca9a43fb69a102afc38026aaa71cc029b2f3a9ae6ca7e43ca4`, OpenMM `8.4.0.dev-4768436`, Python `3.12.16`
- **Isolation:** Stock `spec_present=False, loaded=False`; `OPENMM_OPT_DISABLE=1` `loaded=False`; DSO SHA-256 match `True`; post-run stock check untouched (`spec=None, loaded=False`)
- **Fail-closed controls (4/4):** missing opt-in (`rc=2`), triclinic `double` (`rc=2`), `--tethered` (`rc=2`), bad DSO SHA-256 (`rc=3`)
- **Unit tests:** `python3 -m unittest discover -s tools/openmm-opt -v` (`8/8 PASS`)

| Case | Arm | `loaded` / `active` / `fallback` | `eq_stock` | Force Rel L2 | `\|dE\|` (kJ/mol) / per-atom | Cold (s) | Step (s) | Wall (s) | ns/day | Speedup | RSS (MiB) | VRAM (MiB) | NVE `ΔE` (kJ/mol) / drift (kJ/mol/ns/dof) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `dhfr_cubic` (23,558 at, `mixed`) | `stock` | `F / F / F` | `True` | `0.000e+00` | `0.0000 / 0.000e+00` | `5.5311` | `0.7479` | `10.8091` | `924.19` | `1.000x` | `553.43` | `396.0` | `+4.5084 / 0.04659` |
| `dhfr_cubic` (23,558 at, `mixed`) | `pme` | `T / T / F` | `False` | `2.994e-06` | `0.1312 / 5.569e-06` | `0.6000` | `0.6633` | `4.5987` | `1042.11` | `1.128x` | `440.31` | `278.0` | `-30.0660 / 0.31070` |
| `dhfr_cubic` (23,558 at, `mixed`) | `prolate` | `T / T / F` | `False` | `6.362e-04` | `0.7595 / 3.224e-05` | `0.6885` | `0.4760` | `4.3046` | `1451.99` | `1.571x` | `421.48` | `282.0` | `-3.0728 / 0.03175` |
| `dhfr_triclinic` (20,502 at, `mixed`) | `stock` | `F / F / F` | `True` | `0.000e+00` | `0.0000 / 0.000e+00` | `2.4163` | `0.6682` | `19.0432`* | `1034.47` | `1.000x` | `573.57` | `400.0` | `n/a` |
| `dhfr_triclinic` (20,502 at, `mixed`) | `pme` | `T / T / F` | `False` | `3.018e-06` | `0.0947 / 4.618e-06` | `0.5871` | `0.6195` | `2.2879` | `1115.81` | `1.079x` | `403.11` | `254.0` | `n/a` |
| `dhfr_triclinic` (20,502 at, `mixed`) | `prolate` | `T / T / F` | `False` | `6.070e-04` | `0.8740 / 4.263e-05` | `0.2827` | `0.4622` | `1.8077` | `1495.35` | `1.446x` | `368.41` | `256.0` | `n/a` |

*\*`dhfr_triclinic` `stock` wall time includes one-time solvation/relaxation of the dodecahedral fixture PDB; use `Step (s)` and `ns/day` for matched steady-state speedup. Both `pme` arms emitted only the allowlisted `openmm-opt: PME, alpha 2.62826 /nm, mesh ... float precision` banner; `stock` and `prolate` emitted empty stderr.*
