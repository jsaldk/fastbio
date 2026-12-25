# fasttree-fast (v0.3.0)

> **Original Tool:** [FastTree 2.1.8 / FastTreeMP 2.1.8](http://www.microbesonline.org/fasttree/)
> **Original Authors:** Morgan N. Price, Paramvir S. Dehal, Adam P. Arkin (Lawrence Berkeley National Lab)
> **Paper:** Price MN, Dehal PS, Arkin AP (2010). *FastTree 2 – Approximately Maximum-Likelihood Trees for Large Alignments.* PLoS ONE 5(3): e9490. [doi:10.1371/journal.pone.0009490](https://doi.org/10.1371/journal.pone.0009490)
> **Upstream License:** GNU GPL v2 or later (this port is GPL-2.0-or-later too, see [LICENSE](LICENSE))
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`fasttree-fast` is a Rust + C SIMD + CUDA re-implementation of FastTree 2.1.8, built with
double precision (`-DUSE_DOUBLE`). It gives **the same trees, support values, log-likelihoods
and log files as the double-precision FastTree build, bit for bit, at every thread count.**
It accepts the same command line, and the multithreaded run is reproducible: FastTreeMP turns
off parts of the search and gives run-to-run different trees, but `fasttree-fast -threads N`
returns the serial FastTree result.

Where the time goes:

* **CPU.** The binary is multithreaded and keeps the upstream floating-point order: there is no
  FMA, SIMD lanes run across independent positions, and every reduction is summed in upstream
  order. The parallel work covers:
  * pair distances, top-hit scans and the NJ join search;
  * ME profile averaging and distances;
  * the three NNI topologies of each ML quartet, run speculatively;
  * tree-wide profile recomputes and likelihoods;
  * the SH-like support tests.

  The kernels are AVX-512 / AVX2 / scalar, picked at runtime by CPUID. Nothing is built with
  `-march=native`, so the binary runs on AVX2-only machines.
* **GPU.** The top-hits seed scan is the all-against-all leaf distance part of NJ. It can run on
  a CUDA GPU, with the CUDA 13 or CUDA 12 library loaded at runtime via `dlopen`. The results are
  identical to the CPU. Auto mode falls back to the CPU when no GPU is usable.
  Experimental [CUDA SH support](SH_CUDA.md) also batches bootstrap replicates during
  ML split testing when explicitly enabled. NJ joins, ME/ML NNI, SPR, branch lengths
  and quartet likelihoods still run on the CPU.

**Speed targets.** Each greedy join, NNI and SPR move depends on earlier moves. Measure
the independent bootstrap workload and whole inference separately before attributing
any speedup to the new offload.

## v0.3.0 Pure-CPU Release

Default mode is now pure CPU (`--device cpu`, 0 VRAM, no `libcuda` loaded). Opt-in CUDA 13/12
support remains available via `--device auto` or `--device cuda`.

Key changes from v0.2.0:
* Fused C SIMD posterior kernels (`ft_post_aa_range`, `ft_post_nt_mat_range`, `ft_post_jc_range`)
  with batched AA `fm1`/`fm2` prep to avoid store-to-load forwarding stalls and
  `_mm256_permute4x64_pd` in-register reductions for 4-state posteriors.
* Dedicated `__attribute__((target("avx2")))` wrappers with inlined 4x4 helpers, `nc == 4`
  specialization, and L1-resident `lkb[256]` block folding (`ft_lk_mat_serial`, `ft_lk_jc_serial`).
* Zero-allocation hot paths: thread-local prefix/scratch buffers in `fastml`/`fastme` and stack
  rate arrays in `ml`.
* Thread-pool contention fix: immutable `OnceLock<Vec<Thread>>` (no fork-path mutex), tuned
  worker spin (`SPIN_WORKER = 2000`), and separate NT/AA parallel thresholds (`4096` / `256`).
* All AVX-512 loads/stores use unaligned intrinsics (`_mm512_loadu_pd`/`_mm512_storeu_pd`).

### v0.2.0 → v0.3.0 (AMD EPYC 7452, AVX2, pure CPU `--device cpu`)

Synthetic phylogenetic MSAs (`nt_400x2000`, `aa_400x600`, `aa_1200x400`), wall time from
`/usr/bin/time -v`. All 15/15 v0.3.0 runs are byte-identical to v0.2.0 (1t = 8t = 16t), and
all stock-comparable runs are byte-identical to serial upstream FastTree 2.1.8.

| Dataset | Threads | Stock | v0.2.0 | v0.3.0 | vs v0.2.0 | vs Stock | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| nt 400 x 2000, `-nt` (JC) | 1 | 15.845 s | 13.996 s | 14.130 s | 0.99x | 1.12x | 37.0 MiB |
| nt 400 x 2000, `-nt` (JC) | 8 | 12.206 s | 15.055 s | 10.776 s | **1.40x** | 1.13x | 36.9 MiB |
| nt 400 x 2000, `-nt` (JC) | 16 | 12.281 s | 16.815 s | 10.787 s | **1.56x** | 1.14x | 35.3 MiB |
| nt 400 x 2000, `-nt -gtr -gamma` | 1 | 22.491 s | 21.144 s | 18.564 s | **1.14x** | 1.21x | 53.2 MiB |
| nt 400 x 2000, `-nt -gtr -gamma` | 8 | 18.379 s | 17.299 s | 14.653 s | **1.18x** | 1.25x | 53.0 MiB |
| nt 400 x 2000, `-nt -gtr -gamma` | 16 | 18.294 s | 17.590 s | 13.301 s | **1.32x** | 1.38x | 46.8 MiB |
| aa 400 x 600, `-wag` | 1 | 28.019 s | 12.541 s | 11.626 s | **1.08x** | **2.41x** | 55.9 MiB |
| aa 400 x 600, `-wag` | 8 | 20.269 s | 9.404 s | 8.103 s | **1.16x** | **2.50x** | 58.0 MiB |
| aa 400 x 600, `-wag` | 16 | 19.826 s | 9.288 s | 8.863 s | **1.05x** | **2.24x** | 54.8 MiB |
| aa 400 x 600, `-lg` | 1 | — | 12.943 s | 12.274 s | **1.05x** | — | 53.0 MiB |
| aa 400 x 600, `-lg` | 8 | — | 9.666 s | 8.071 s | **1.20x** | — | 55.0 MiB |
| aa 400 x 600, `-lg` | 16 | — | 9.944 s | 8.057 s | **1.23x** | — | 56.8 MiB |
| aa 1200 x 400, `-wag` | 1 | — | 26.209 s | 24.843 s | **1.05x** | — | 103.9 MiB |
| aa 1200 x 400, `-wag` | 8 | — | 22.673 s | 19.808 s | **1.14x** | — | 105.9 MiB |
| aa 1200 x 400, `-wag` | 16 | — | 23.037 s | 20.853 s | **1.10x** | — | 103.8 MiB |

## Speed and memory (Before → After)

The full receipt is in `RECEIPT.md` in the release directory. Both tables use the same inputs and
the same flags as the upstream run. Wall time is from `/usr/bin/time -v`, and peak RAM is its
max RSS. "Parity" compares our Newick output with the upstream double-precision **FastTree**
output on the same input.

### GPU (NVIDIA RTX A5000 node, 16 CPU threads; Before = upstream FastTreeMP, 16 threads, same node)

| Dataset | Mode | Speedup | Time Before → After | Host RAM Before → After | VRAM | Tree vs upstream FastTree |
|---|---|---|---|---|---|---|
| protein 14608 x 860 (PF20150) | **GPU** (`--device cuda`, A5000 + 16 thr) vs FastTreeMP-16 | **3.16x** | 23.9 min → 7.6 min (1436 s → 455 s) | 622 MiB → 762 MiB | 0 → 286 MiB | identical (= `--device cpu`) |
| protein 14608 x 860 (PF20150) | CPU-only on the same node (`--device cpu`, 16 thr) vs FastTreeMP-16 | **3.13x** | 23.9 min → 7.6 min (1436 s → 459 s) | 622 MiB → 613 MiB | — | identical |
| DNA 20000 x 10925, -nt -gtr -gamma | **GPU** (A5000 + 16 thr) vs our CPU-only, same node | 1.01x (top hits 51.0 s → 12.5 s) | 55.4 min → 54.7 min | 5.17 GiB → 5.33 GiB | 0 → 706 MiB | identical (= `--device cpu`) |
| DNA 20000 x 10925, -nt -gtr -gamma | FastTreeMP-16, same GPU node | n/r | n/r: the run was preempted twice after ~2 h; on the AVX2 EPYC 7702 node below, FastTreeMP-16 took 74.2 min vs our 33.6 min | — | — | — |

In these historical runs the GPU ran only the top-hits seed scan. Everything after it (NJ joins, NNI, SPR, branch
lengths, SH tests) is CPU work, so on a 16-core node the GPU build is about as fast as the CPU
build overall. Its gain is in the top-hits phase of large inputs: on nt20000 the scan drops
from 51 s on 16 CPU threads to 12.5 s on the GPU.

### CPU (AMD EPYC 7702 node, AVX2 only, pinned to 16 cores / 1 core)

| Dataset | Mode | Speedup | Time Before → After | Peak RAM Before → After | Tree vs upstream FastTree |
|---|---|---|---|---|---|
| protein 380 x 1887 (PF09847) | 16 threads vs FastTreeMP (16 thr) | **4.05x** | 41.2 s → 10.2 s | 75 MiB → 81 MiB | identical |
| protein 380 x 1887 (PF09847) | 1 thread vs FastTree | **1.88x** | 52.0 s → 27.6 s | 64 MiB → 65 MiB | identical |
| protein 1648 x 782 (PF26127) | 16 threads vs FastTreeMP (16 thr) | **2.97x** | 83.1 s → 28.0 s | 186 MiB → 197 MiB | identical |
| protein 1648 x 782 (PF26127) | 1 thread vs FastTree | **2.03x** | 118.7 s → 58.6 s | 190 MiB → 196 MiB | identical |
| protein 1648 x 782, -wag -gamma | 16 threads vs FastTreeMP (16 thr) | **3.11x** | 88.0 s → 28.3 s | 184 MiB → 196 MiB | identical |
| protein 1648 x 782, -wag -gamma | 1 thread vs FastTree | **2.10x** | 121.4 s → 57.9 s | 190 MiB → 194 MiB | identical |
| protein 14608 x 860 (PF20150) | 16 threads vs FastTreeMP (16 thr) | **2.63x** | 14.6 min → 332.5 s | 603 MiB → 599 MiB | identical |
| protein 14608 x 860 (PF20150) | 1 thread vs FastTree | **1.90x** | 23.7 min → 12.5 min | 591 MiB → 611 MiB | identical |
| protein 43934 x 755 (PF13640) | 16 threads vs FastTreeMP (16 thr) | **2.46x** | 29.7 min → 12.0 min | 1.20 GiB → 1.15 GiB | identical |
| protein 43934 x 755 (PF13640) | 1 thread vs FastTree | **1.74x** | 49.8 min → 28.6 min | 1.11 GiB → 1.16 GiB | identical |
| DNA 500 x 3418, -nt -gtr -gamma | 16 threads vs FastTreeMP (16 thr) | **1.88x** | 41.4 s → 22.0 s | 72 MiB → 83 MiB | identical |
| DNA 500 x 3418, -nt -gtr -gamma | 1 thread vs FastTree | **1.08x** | 48.1 s → 44.7 s | 74 MiB → 78 MiB | identical |
| DNA 5000 x 6852, -nt (JC) | 16 threads vs FastTreeMP (16 thr) | **1.99x** | 542.0 s → 272.5 s | 682 MiB → 735 MiB | identical |
| DNA 5000 x 6852, -nt (JC) | 1 thread vs FastTree | **1.13x** | 11.8 min → 10.5 min | 681 MiB → 722 MiB | identical |
| DNA 5000 x 6852, -nt -gtr -gamma | 16 threads vs FastTreeMP (16 thr) | **2.17x** | 12.0 min → 331.9 s | 896 MiB → 943 MiB | identical |
| DNA 5000 x 6852, -nt -gtr -gamma | 1 thread vs FastTree | **1.02x** | 14.8 min → 14.6 min | 892 MiB → 928 MiB | identical |
| DNA 20000 x 10925, -nt -gtr -gamma | 16 threads vs FastTreeMP (16 thr) | **2.21x** | 74.2 min → 33.6 min | 4.85 GiB → 5.16 GiB | identical |
| DNA 20000 x 10925, -nt -gtr -gamma | 1 thread vs FastTree | **0.96x** | 98.3 min → 102.2 min | 4.79 GiB → 5.04 GiB | identical |

All 18 trees are byte-identical to upstream serial FastTree. Upstream FastTreeMP-16's own trees
differ from FastTree's: normalized RF distance 0.02–0.41 on these sets.

## Drop-In Usage

```sh
# exactly like FastTree / FastTreeMP
fasttree-fast -lg -gamma alignment.fa > tree.nwk
fasttree-fast -nt -gtr -gamma -log run.log alignment.fa > tree.nwk
fasttree-fast -threads 16 -spr 4 -mlacc 2 -slownni alignment.fa > tree.nwk   # same tree as -threads 1

# drop-in wrappers (no hardcoded paths): wrappers/FastTree, wrappers/FastTreeMP
wrappers/FastTree   -wag alignment.fa > tree.nwk         # 1 thread unless OMP_NUM_THREADS/FASTTREE_THREADS
OMP_NUM_THREADS=16 wrappers/FastTreeMP -nt alignment.fa > tree.nwk

# extensions
fasttree-fast --info                    # version, CPU SIMD level, GPU library/device
fasttree-fast --device cpu ...          # default: pure CPU, never touch a GPU
fasttree-fast --device cuda ...         # require a GPU (exit 1 if none)
fasttree-fast --device auto ...         # opt-in: GPU for top-hits scan when >= 1000 sequences, else CPU
fasttree-fast -threads 8 ... | --cpu 8  # thread count (also OMP_NUM_THREADS); capped at the CPUs this process may use
```

All upstream options are supported, including `-wag`, `-lg`, `-nt`, `-gtr`, `-gamma`, `-cat`,
`-nocat`, `-spr`, `-sprlength`, `-mlacc`, `-slownni`, `-nosupport`, `-boot`, `-pseudo`,
`-fastest`, `-bionj`, `-noml`, `-nome`, `-mllen`, `-intree`, `-intree1`, `-constraints`,
`-makematrix`, `-n`, `-quote`, `-quiet`, `-nopr`, `-out`, `-log` and `-seed`. They behave as
in FastTree 2.1.8. `-lg` follows later FastTree releases.

The C ABI (`libfasttree_fast.so`, `include/fasttree_fast.h`) exposes
`int fasttree_main(int argc, const char *const *argv)`. It runs one FastTree command line inside
the host process.

## Requirements & Build

* Linux x86-64 with glibc ≥ 2.34. The binary and `libfasttree_fast.so` link only `libc`, `libm`
  and `libgcc_s`.
* Optional GPU: an NVIDIA driver that supports CUDA 13 (`libfasttree_cuda.so`: sm_75, 80, 86, 89,
  90 and 120, plus compute_120 PTX) or CUDA 12 (`libfasttree_cuda_cu12.so`: sm_75 to sm_90, plus
  compute_90 PTX). Both are linked statically against cudart, and `ldd` shows `libc` only.
  The binary looks for them next to itself, then in `../lib`, or at `FASTTREE_CUDA_LIB`.

```sh
cargo build --release                      # binary + libfasttree_fast.so (Rust + C kernels via build.rs)
cargo test --release                       # unit tests incl. bit-exact kernel hashes vs the C harness
scripts/build_cuda.sh <outdir>             # both CUDA libraries (needs nvcc 13 and 12)
REF=FastTree NEW=target/release/fasttree-fast DATA=<dir> OUT=<dir> EXTRA="-threads 8" \
  scripts/parity_suite.sh                  # 42-case flag matrix vs upstream: stdout, logs, stderr
```

Environment knobs: `FASTTREE_CUDA_LIB`, `FT_REFERENCE=1` (runs the plain port with no fast
paths), `FT_PROF=<file>` (built-in sampling profiler, report with `scripts/prof_report.sh`).

## Optional native tree comparison

For checking **two completed trees**, `scripts/compare_trees.c` computes the
same unrooted Robinson–Foulds distance and maximum branch length and support
differences as the Python comparator. This is a separate CLI. The tree
inference engine and the existing Python script are unchanged.

```sh
cc -std=c11 -O3 scripts/compare_trees.c -lm -o /tmp/compare-trees
/tmp/compare-trees a.nwk b.nwk
python3 scripts/test_compare_trees.py
python3 scripts/bench_compare_trees.py /tmp/compare-trees --leaves 16384 --near
python3 scripts/bench_compare_trees.py /tmp/compare-trees --leaves 65536
python3 scripts/bench_compare_trees.py /tmp/compare-trees --pair a.nwk b.nwk
```

Supply one compact FastTree Newick tree per file, with matching unique leaf
names. Simple single-quoted labels, finite decimal branch lengths, optional
numeric supports, multifurcations and unary nodes are supported. Do not use
embedded quotes, comments, wrapped trees, or whitespace around delimiters.
As in the Python oracle, identical text after newline conversion takes an
unparsed shortcut. For different files, parse errors and duplicate or
mismatched leaf names give status 2. A successful comparison exits 0 even
if the trees differ. The least leaf is the anchor. Its terminal branch
is excluded from the length comparison for trees of three or more leaves.
If the root induces the same split twice, the last postorder annotation wins.

The iterative parser records DFS intervals. Rotating both leaf orders to
begin with the anchor lets every unrooted split use its contiguous side
away from the anchor. A range-min/max index checks contiguity in the other
order exactly, then binary search checks whether that interval is an edge.
This takes O(n log n) time for bounded label lengths and O(n) auxiliary space.

### Local comparison timings

One CPU process at a time on AMD EPYC 9V74, GCC 14.2.0 `-O3` and Python 3.12.16.
Median of nine measured runs per arm after warm-up, alternating order, including
process start and file I/O. Each run checked stdout against `compare_trees.py`.
Small files are dominated by startup. These figures apply only to comparison.

| Input | Python → C (ms) | Speedup |
|---|---:|---:|
| 1KP, 87 leaves | 18.633 → 1.130 | 16.49× |
| Synthetic, 1,024 shuffled | 31.704 → 1.945 | 16.30× |
| Synthetic, 16,384 shuffled | 451.387 → 16.885 | 26.73× |
| Synthetic, 16,384 two labels exchanged | 499.798 → 14.088 | 35.48× |
| Synthetic, 65,536 shuffled | 3,183.468 → 76.348 | 41.70× |

The first 25 paired trees in the [ASTRAL test data](https://github.com/smirarab/ASTRAL/tree/068a4b2497f61c866c4727bfbfd78b4361ba27c8/main/test_data)
(`1KP-genetrees.tre` and `1KP-genetrees-BS10.tre`) matched the Python output
25/25, including 23 distinct pairs and two identical pairs. For the timing, use
`sed -n '25p'` on each source to make the two single-tree files for `--pair`.
That pair has RF 12/156, maximum length difference 0.0474 and no support
difference. The benchmark script emits the input digests, raw timings and result.
