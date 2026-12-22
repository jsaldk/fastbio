# Experimental CUDA bootstrap support

This path evaluates SH-like support for eligible splits during ML inference. It
requires both `--device cuda` and `FASTTREE_CUDA_SH=1` or `check`. The usual
CPU, auto, reference and seed-only CUDA paths are unchanged. Rebuild both the
binary and the CUDA library. Older ABI-2 libraries still support the seed scan,
but an explicit SH request fails if the extension is missing.

## Check actual inference first

From this directory on a machine with both supported CUDA toolchains:

```sh
cargo test --release
cargo build --release
bash scripts/build_cuda.sh "$PWD/target/sh-lib"
export FASTTREE_CUDA_LIB="$PWD/target/sh-lib/libfasttree_cuda.so"
python3 scripts/bench_sh_cuda.py target/release/fasttree-fast alignment.faa --threads 16 --boot 1000
```

For CUDA 12 use `libfasttree_cuda_cu12.so`. For nucleotide alignments pass
`--nt`. To run directly, use the normal FastTree arguments:

```sh
FASTTREE_CUDA_SH=check target/release/fasttree-fast --device cuda -threads 16 -boot 1000 alignment.faa > checked.nwk
FASTTREE_CUDA_SH=1 target/release/fasttree-fast --device cuda -threads 16 -boot 1000 alignment.faa > tree.nwk
```

Check mode evaluates the existing Rust support function on each eligible split
and compares every **unrounded** support value bitwise before accepting the GPU
result. The benchmark requires positive coverage and identical Newick bytes.
It performs one check run, warms up each mode, then reverses mode order on
alternate trials. It reports raw wall times, medians and speedups against
the all-CPU and existing CUDA modes. The latter is labelled `cuda_seed` in
the timing arrays. The script checks seed rows used across CUDA runs and
leaves `speedup_vs_seed_only` null when none were consumed. Each process includes CUDA
startup where applicable, transposition, packing, transfers, computation and I/O.

## Isolate the bootstrap cost

```sh
flags="-O3 -std=c++17 -fopenmp -ffp-contract=off -fno-fast-math"
g++ $flags tests/sh_batch.cpp -o /tmp/sh-host
OMP_NUM_THREADS=16 /tmp/sh-host
g++ $flags -DFT_SH_NATIVE tests/sh_batch.cpp "$FASTTREE_CUDA_LIB" -o /tmp/sh-native
OMP_NUM_THREADS=16 /tmp/sh-native
```

The host suite compares each vote against a separate, row-major scalar oracle.
It covers ties, zero and tiny likelihoods, partial blocks, and 1024/1025 sites.
Native mode checks device counts, including reuse of the workspace for a
shorter second batch with a fresh sentinel and a check for writes past its end.
The two large cases use nine alternating measurements.
Both timed paths include host logs. Device timing includes column transposition,
packing, device allocation, upload, kernel, synchronized download and release.
It excludes one-time context startup. The CPU baseline here is an OpenMP C++
implementation of the vote calculation. Use the CLI comparison for the actual
Rust baseline. A 5× or 100× result requires measurement for the specific scope.

## Data layout and boundaries

FastTree generates its original random columns once per tree. A transposed
copy on the GPU lets adjacent replicate threads read adjacent column indices.
Each thread accumulates all three topologies in the CPU's FP64 order. Up to
1024 sites fit the kernel's 24 KiB shared-memory budget per block. Longer
alignments read site logs directly from device memory. Only integer vote
counts are reduced in parallel. Bad splits retain zero support and never
enter a batch. Distance-based local bootstraps are unchanged.

Additional device bytes are approximately `4 × sites × boot` for draws plus
`(24 × (sites + 1) + 4) × batch_capacity` for input and counts. Small batches
may lose time to transfers. Inspect both stage and whole-run measurements
before enabling this on a workload.
