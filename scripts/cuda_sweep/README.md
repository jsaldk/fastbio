# Experimental CUDA symbol and ptxas sweep

Run from the checkout root on a dedicated Linux GPU with Python 3.10+, NumPy,
a matching NVIDIA driver and CUDA toolkit (nvcc, ptxas, cuobjdump in one bin
directory). The first visible GPU sets the target architecture. Use a fresh
output directory on local storage.

```sh
python3 -m unittest discover -s scripts/cuda_sweep -v
python3 scripts/cuda_sweep/sweep.py --out "$(mktemp -d)/run" --rounds 24
```

Choose `--tool mmseqs` or `--tool jet2` to restrict the run. The default runs
six MMseqs ungapped single-tile variants (K=2/4/6/8/12/16) and JET2 pair
scoring. MMseqs exercises 4 × 8,195 scores per variant with 31 repeated
target patterns, padding, saturation, reverse keys and a partial last
block. JET2 covers 34,952 pairs with terminal gaps and a partial final warp
of columns. Inputs are synthetic. This measures kernel execution only.
It cannot establish CLI equivalence, search sensitivity or application speedup.

For each source the harness emits PTX once. For each kernel it changes only
the selected .entry name, then assembles original and lowercase cutlass_
symbols with ptxas -O3 and -O2. Each cubin gets three checked warm-ups.
Every launch starts with the bitwise complement of the expected output and
must match an independent CPU calculation byte for byte. Failures abort
the sweep. The tests cover the harness and reference calculations on CPU.

CUDA events surround one launch at a time. Transfers, compilation and CPU
comparison are outside that interval. Unique variants rotate order by
round. When normalized cuobjdump text including instruction encodings
and ptxas resources agree, the alias points to the timed variant via
`timed_as`. Missing resource metadata disables deduplication. Each case
retains PTX, cubins, SASS, compiler logs (registers, stack, spills),
individual samples and median paired speedups relative to plain -O3.
Only complete sweeps produce `summary.json`. Compare runs separately for
each GPU and toolkit. This probe cannot change build or runtime defaults.

To extend the sweep, register an isolated .cu file in SOURCES and add a
Fixture factory. Its params callable must mirror the native argument ABI,
including by-value structures. This runner expects a 2D grid, 256 threads
per block, no dynamic shared memory and one fully overwritten output.
Check against upstream and full application workloads before using any
candidate outside the probe.

## Non-MMA negative controls

The separate opt-in runner uses the same seven entry points, synthetic
fixtures and independent CPU references. It needs Python 3.10+, NumPy and
one CUDA 13.3+ toolchain on PATH. Use a fresh directory on local storage.

```sh
python3 -B -m unittest discover -s scripts/cuda_sweep -v
python3 -B scripts/cuda_sweep/pragma_controls.py --out "$(mktemp -d)/controls" --rounds 8
```

The default covers both tools. Use `--tool jet2` for one quick case or
`--tool mmseqs` for the six ungapped kernels. We compile
one PTX source per tool, require PTX 9.3+ and a native target, then make
four copies per kernel for each of ptxas O3 and O2.

- `plain` preserves the input.
- `cutlass` changes the selected entry name only.
- `pragma` inserts `.pragma "mma_throughput";` at that entry's opening brace.
- `both` applies both edits to that entry.

The runner refuses pre-existing hints, tensor instructions, assembler
warnings and diagnostics indicating an ignored hint. The compiler can
accept a directive without changing any instructions. Identical SASS
alone cannot tell us why. The per-kernel `assembly.json` compares all six
pairs within each level using the complete instruction words, including
scheduling bits. Resource dumps and compiler logs are separate evidence.

Every variant runs three checked warm-ups and every measured round, even
when code hashes agree. The order rotates across multiples of eight
rounds. Every launch must match the independent CPU output byte for byte.
`summary.json` appears only after all requested kernels succeed. The
paired timing ratios divide the plain O3 time by each variant time.
These integer
controls test compiler behavior outside tensor operations. They cannot
qualify a production implementation or establish tensor-core performance.
