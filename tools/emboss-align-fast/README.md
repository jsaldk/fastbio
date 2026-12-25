# emboss-align-fast

> **Original Tool:** EMBOSS 6.6.0.0 `needle` (Needleman–Wunsch global alignment) and `water` (Smith–Waterman local alignment)
> **Original Authors:** Peter Rice, Ian Longden & Alan Bleasby (EMBOSS: The European Molecular Biology Open Software Suite)
> **Paper:** Rice P., Longden I., Bleasby A. *EMBOSS: The European Molecular Biology Open Software Suite.* Trends in Genetics 16(6):276–277 (2000). [doi:10.1016/S0168-9525(00)02024-2](https://doi.org/10.1016/S0168-9525(00)02024-2)
> **Upstream License:** GPL-2.0 (applications), LGPL-2.0 (AJAX/NUCLEUS libraries) — this rewrite is GPL-2.0-or-later.
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

A single native binary that reproduces `needle` and `water` **byte for byte**: the same Score, Length, Identity, Similarity and Gaps, the same alignments, tie-breaks and `srspair` / `pair` / `markx0` report text. It runs the dynamic programming on multithreaded AVX-512 / AVX2 SIMD lanes, or on CUDA GPUs.

## Speed and memory: Before (EMBOSS 6.6.0.0) → After

Query: one 357-aa protein (UniRef50). Database: public UniRef50 proteins, mean length 790 aa. Production pipeline settings: `-gapopen 9 -gapextend 2 -nobrief`. Every "after" report below is **byte-identical** to the EMBOSS report (`Rundate` and output-file name aside). EMBOSS is single-threaded.

### CPU: AMD EPYC 7702 (AVX2, no AVX-512), same session

| workload | EMBOSS | fast, 1 thread | fast, 16 threads | speedup 1 t / 16 t | peak RAM EMBOSS → fast 1 t / 16 t |
|---|---:|---:|---:|---:|---:|
| needle 1 × 500 (0.14 Gcells) | 1.55 s | 0.10 s | 0.03 s | 15× / 52× | 20 MB → 8 / 72 MB |
| water 1 × 500 | 2.35 s | 0.08 s | 0.03 s | 29× / 78× | 19 MB → 9 / 70 MB |
| needle 1 × 5,000 (1.41 Gcells) | 15.37 s | 0.88 s | 0.14 s | 17× / 110× | 23 MB → 52 / 104 MB |
| water 1 × 5,000 | 23.47 s | 0.66 s | 0.11 s | 36× / 213× | 21 MB → 21 / 100 MB |
| needle 1 × 27,546 (7.77 Gcells) | 85.64 s | 4.81 s | 0.57 s | 18× / 150× | 21 MB → 197 / 244 MB |
| water 1 × 27,546 | 129.22 s | 3.68 s | 0.43 s | 35× / 300× | 19 MB → 74 / 158 MB |

On the 27,546-pair job, needle goes from 91 Mcells/s and 322 alignments/s to 13.6 Gcells/s and 48,300 alignments/s. CPUs with AVX-512 use 32 lanes of 16 bits instead of 16. Forcing `EAF_SIMD=avx2` or `scalar` gives identical output.

### v0.2.0 CPU upgrade (v0.1.0 → v0.2.0, AMD EPYC 7452 AVX2, median of 3 runs)

Workload: 1 × 5,000 synthetic proteins (357-aa query, ~790-aa mean length), `-gapopen 9 -gapextend 2 -nobrief --device cpu`. Changes in v0.2.0: unaligned ZMM loads/stores across all AVX-512 kernels (0 aligned user-buffer ops), single-row in-place DP buffers (2× smaller needle / 1.5× smaller water working set), interior-vs-tail column loop split, reusable per-thread scratch buffers (profile, borders, trace, DP work), sequential-write profile layout, and allocation-free report formatting.

| program | threads | v0.1.0 wall (peak RSS) | v0.2.0 wall (peak RSS) | speedup | parity |
|---|---:|---:|---:|---:|---|
| needle | 1 | 1.19 s (52.2 MB) | 1.17 s (51.0 MB) | 1.02× | byte-exact |
| needle | 8 | 0.45 s (78.0 MB) | 0.42 s (90.0 MB) | 1.07× | byte-exact |
| needle | 16 | 0.43 s (141.0 MB) | 0.35 s (152.0 MB) | 1.23× | byte-exact |
| water | 1 | 0.75 s (24.0 MB) | 0.69 s (25.0 MB) | 1.09× | byte-exact |
| water | 8 | 0.15 s (77.0 MB) | 0.14 s (82.0 MB) | 1.07× | byte-exact |
| water | 16 | 0.16 s (132.2 MB) | 0.12 s (143.0 MB) | 1.33× | byte-exact |

### GPU: NVIDIA RTX A5000 (1 CPU core allotted), EMBOSS on the same node

| workload | EMBOSS | fast `--device cuda` | speedup | kernel throughput | peak VRAM / host RAM EMBOSS → fast |
|---|---:|---:|---:|---:|---:|
| needle 1 × 5,000 (1.41 Gcells) | 19.09 s | 0.52 s | 37× | 67 GCUPS | – / 25 MB → 1.6 GiB batch / 153 MB |
| water 1 × 5,000 | 22.20 s | 0.39 s | 57× | 96 GCUPS | – / 22 MB → 1.6 GiB batch / 121 MB |
| needle 1 × 27,546 (7.77 Gcells) | 101.45 s | 1.57 s | 65× | 74–80 GCUPS | – / 23 MB → 4.3 GiB / 360 MB |
| water 1 × 27,546 | 121.11 s | 0.77 s | 157× | 111–113 GCUPS | – / 19 MB → 4.0 GiB / 203 MB |

The DP kernels take about 0.1 s of the 1.57 s needle run on 27,546 pairs. The rest is CUDA start-up plus formatting and writing the 153 MB report on the one allotted core. The CUDA 12 library gives the same results and timings within noise. GPU memory is batched under a 4 GiB budget (`EAF_GPU_MEM_MB`), so the card can be shared through Slurm shards. `--device auto` only uses the GPU for batches worth more than ~1 s per CPU thread; below that the CPU is faster than CUDA start-up.


## Drop-In Usage

```bash
# 1. Same command lines as EMBOSS (argv[0] selects the program)
ln -s emboss-align-fast needle
ln -s emboss-align-fast water
needle -asequence a.fa -bsequence db.fa -gapopen 10 -gapextend 0.5 -outfile out.needle
water  a.fa db.fa -gapopen 9 -gapextend 2 -nobrief -auto -outfile out.water

# 2. Or as a subcommand
emboss-align-fast needle -sprotein a.fa -sprotein db.fa -gapopen=9 -gapextend=2 -nobrief -outfile=x

# 3. Or via the portable wrappers (no hardcoded paths): put wrappers/ first in PATH
export PATH=/path/to/emboss-align-fast/wrappers:$PATH   # finds the binary next to/above the wrapper, $EAF_BIN, or on PATH
```

Supported EMBOSS qualifiers: `-asequence`, `-bsequence` (all records: 1-vs-N), `-sprotein`/`-snucleotide`/`-sformat`, `-gapopen`, `-gapextend`, `-endweight`, `-endopen`, `-endextend`, `-datafile` (builtin EMBOSS matrix name or a matrix file), `-brief`/`-nobrief`, `-outfile`, `-aformat` (`srspair`, `pair`, `markx0`), `-awidth`, `-stdout`, `-auto`, unique prefixes and `-x=value` forms. The header `Commandline:` echo follows EMBOSS's rules. Unsupported qualifiers fail with an error; they are never silently ignored.

Extensions (never echoed into the report):

| flag | meaning |
|---|---|
| `--device auto\|cuda\|cpu` | `auto` (default) uses the GPU only for batches worth more than ~1 s per CPU thread (≥ threads·10⁹ DP cells, `EAF_GPU_MIN_CELLS`) and falls back to the CPU if no GPU is usable; `cuda` requires a GPU and fails if none is usable; `cpu` never touches CUDA. |
| `--threads N` (`--cpu N`, `-threads N`) | CPU worker threads (default: all CPUs in the affinity mask, or `EAF_THREADS`). Workers block on a condition variable, never spin, so `taskset -c 0 … --threads 8` is safe. |
| `--mvn` | align every record of `-asequence` (M-vs-N) instead of only the first. |
| `--info` | print SIMD level, threads, CUDA device and library. |

Environment: `EAF_SIMD=scalar|avx2` forces a lower SIMD level. `EAF_MEM_BUDGET_MB` caps CPU traceback memory (default 8 GiB). `EAF_GPU_MEM_MB` caps GPU memory (default 4 GiB, ≤70 % of free). `EAF_CUDA_LIB` sets the explicit CUDA library path(s). `EAF_PROFILE=1` prints stage timings.

### Files (`scripts/stage_dist.sh` layout)

| file | links | purpose |
|---|---|---|
| `bin/emboss-align-fast` (+ `needle`, `water` symlinks) | libc, libgcc_s | CLI (needle + water) |
| `lib/libemboss_align_fast.so` + `include/emboss_align_fast.h` | libc, libgcc_s | C ABI: `eaf_align`, `eaf_align_batch`, `eaf_result_free`, `eaf_last_error`, `eaf_version` (example: `examples/capi_smoke.c`) |
| `lib/libemboss_align_cuda.so` | libc only (dlopen'd) | CUDA 13: `sm_75 sm_80 sm_86 sm_89 sm_90 sm_120` + `compute_120` PTX |
| `lib/libemboss_align_cuda_cu12.so` | libc only (dlopen'd) | CUDA 12: `sm_75 sm_80 sm_86 sm_89 sm_90` + `compute_90` PTX, for drivers older than CUDA 13 |
| `wrappers/needle`, `wrappers/water` | sh | drop-in wrappers, no hardcoded paths |

The CUDA runtime is linked statically into the two CUDA libraries. The CLI loads them with `dlopen` from `../lib` or next to the binary: CUDA 13 first, then CUDA 12 if the CUDA 13 build finds no usable device. The CLI therefore runs unchanged on machines without CUDA. `cuobjdump --list-elf` shows each architecture twice: one cubin is an empty module of the static CUDA runtime, the other holds the four kernels.

## How it stays exact

EMBOSS computes in `float`. For water it mixes in some `double` arithmetic, and its tracebacks compare floats with `E_FPEQ` tolerances. When every score and penalty is a multiple of 1/2ᵏ (all EMBOSS matrices; penalties such as 10/0.5, 9/2), and the alignment is small enough that every value stays below 2²⁴ in those units, the float computation is exact. We then replay it in 32-bit integers. The tolerance test `E_FPEQ(x, x)` becomes `|x| < 32`, because in `float`, `x ± 1.192e-6` rounds back to `x` for `|x| ≥ 32`.

The forward pass records every traceback decision as one byte per cell, so the EMBOSS walk, including its tie-breaking quirks, replays from those bits. Pairs that fall outside the exact domain (for example `-gapopen 10.3`) go to a literal port of `embaln.c`. Both paths are tested against each other (`cargo test`) and against `/usr/bin/needle` / `/usr/bin/water` (`scripts/parity.py`).

## Build

```bash
cargo build --release                      # CLI + C ABI (needs only a C compiler; no -march=native)
scripts/build_cuda.sh target/release       # both CUDA libraries (NVCC13 / NVCC12 override nvcc paths)
cargo test --release
scripts/stage_dist.sh target/release target/release dist   # relocatable bin/ lib/ include/ wrappers/, checks ldd + cuobjdump
python3 scripts/parity.py --fast <dir with needle/water links> --pool proteins.fa --work /var/tmp/parity
```

## License

GPL-2.0-or-later (see `LICENSE`), like EMBOSS's applications. The scoring matrices in `data/matrices/` are the EMBOSS data files.
