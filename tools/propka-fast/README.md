# propka-fast

An experimental CPU adapter for [PROPKA at 8098bd9b](https://github.com/jensengroup/propka/tree/8098bd9b762b474c916a54c5c41cc2525524be31). PDB in, ordinary upstream `.pka` out. Run it in a dedicated process. It depends on Python and upstream PROPKA. FastBio defaults stay unchanged.

## Measurements

On a single AMD EPYC 9V74 CPU thread with Python 3.12.16 and GCC 14.2, a full 4DFR calculation took **279 ms** instead of 898 ms. A [fresh process](cold.json) including startup and the wrapper took **454 ms** instead of 1,026 ms, a 2.26× speedup over five paired CLI runs. Filesystem caches could be warm.

| PDB case | Stock → fast, ms | Speedup |
|---|---:|---:|
| 4DFR | 897.7 → 279.1 | 3.22× |
| 1FTJ chain A | 287.9 → 101.6 | 2.83× |
| 3SGB | 166.8 → 67.9 | 2.46× |
| 1HPX | 145.5 → 66.0 | 2.21× |
| 3SGB subset | 55.3 → 55.9 | 0.99× |
| 1HPX warning fixture | 2.6 → 2.8 | 0.92× |
| Issue 140 sample | 5.0 → 5.2 | 0.96× |

[Raw warm timings and PDB hashes](receipt.json) use medians of seven alternating pairs after one warm-up pair. The timed call includes file read, calculation and file write. Imports, core validation and loading the shared library are outside that timer. The three small or limited cases lose up to 0.59 ms. Stock remains sensible there.

All seven fixture runs matched byte for byte, including the warning fixture. The harness also compared 4,221 group records across individual conformations and their averages, including 300 titratable entries in the averages. It checks ordered determinants, pKa, burial and energies at full Python precision. These are regression cases with some repeated structures and upstream warnings. They establish numerical agreement on this panel only. Predicted ionization does not establish enzyme pH optimum or accuracy against measured data.

Gemmi was unavailable locally. Both sides used the same import guard that raises on any Gemmi API access. The pinned PDB parser made no such calls. Install upstream with Gemmi for a clean environment replay. mmCIF and other versions are outside this pilot.

## Reproduce locally

Use an isolated environment with a C11 compiler, Make, Python 3.10+ and the pinned upstream checkout with its dependencies. Use local sources for the upstream package and fixtures. From this directory, set `PROPKA_SRC` to the absolute path of that checkout.

```bash
test "$(git -C "$PROPKA_SRC" rev-parse HEAD)" = 8098bd9b762b474c916a54c5c41cc2525524be31
export PYTHONPATH="$PROPKA_SRC${PYTHONPATH:+:$PYTHONPATH}"
make clean check
python3 -m pytest -q "$PROPKA_SRC/tests/test_vector_algebra.py"
python3 benchmark.py "$PROPKA_SRC/tests/pdb" -n 7
python3 cold.py "$PROPKA_SRC/tests/pdb/4DFR.pdb" -n 5
../../wrappers/propka-fast -q "$PROPKA_SRC/tests/pdb/4DFR.pdb"
```

The last command writes to the current directory, as upstream does. Run it in a scratch directory if an output with that name already exists. The other replay commands isolate their output.

## What changes

- Native double precision loops compute radial volumes and heavy atom counts in input order. The exact residue key includes chain and insertion code. The adapter uses upstream cutoffs and weights, disables floating-point contraction and keeps one coordinate snapshot per conformation.
- The second native loop screens backbone groups using every interaction atom. It keeps both cutoff ties and upstream sentinel cases. PROPKA resolves surviving pairs in their original order, including hydrogen-bond angles and ties. Other backbone models fall back to the original routine.
- The upstream [collinear-vector fix](https://github.com/jensengroup/propka/pull/218) stays in place. The local four tests cover the clamp, error restoration, strict cutoffs, residue identity and screening. All 17 upstream vector tests passed as well.
- During the CLI call, two Python module bindings are temporarily replaced, then restored even on error. Use independent processes for concurrent jobs. The adapter checks core source hashes. Use `python3 -m propka` for other versions, alternative input formats or workflows that mutate coordinates during calculation.

Please cite [Olsson et al.](https://doi.org/10.1021/ct100578z) and [Søndergaard et al.](https://doi.org/10.1021/ct200133y). The upstream project declares LGPL-2.1 in its [package metadata](https://github.com/jensengroup/propka/blob/8098bd9b762b474c916a54c5c41cc2525524be31/pyproject.toml). Upstream sources and fixtures are separate dependencies.
