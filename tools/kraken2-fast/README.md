# kraken2-fast

> **Original tool:** [Kraken 2](https://github.com/DerrickWood/kraken2) (classifier of release 2.0.9-beta)
> **Original authors:** Derrick E. Wood, Jennifer Lu, Ben Langmead
> **Paper:** Wood DE, Lu J, Langmead B. *Improved metagenomic analysis with Kraken 2.* Genome Biology 20, 257 (2019). <https://doi.org/10.1186/s13059-019-1891-0>
> **Upstream license:** MIT (Copyright (c) 2017-2018 Derrick Wood)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

kraken2-fast is a single native binary that classifies reads against an existing
Kraken 2 database (`hash.k2d`, `opts.k2d`, `taxo.k2d`) and writes **byte-identical**
output to `kraken2` 2.0.9-beta: the same C/U calls, taxids, k-mer hit strings,
classified/unclassified read files, `--report` and `--use-mpa-style` reports, and
summary counts. It has no Perl and no runtime dependencies. It runs the k-mer search on an NVIDIA
GPU when one is present (CUDA 13 or CUDA 12, loaded at run time). Otherwise it
falls back automatically to a multithreaded AVX-512 / AVX2 / scalar CPU engine.

Database building (`kraken2-build`) is out of scope; use the upstream tools to
build a database once and classify with kraken2-fast.

## Speed and memory

Matched head-to-head runs against upstream `kraken2` 2.0.9-beta: same database, same reads,
same `--threads`, best of 3 runs, warm page cache for both tools. Every kraken2-fast output
below is byte-identical to upstream's. *Wall* is the whole command including the database
load; *classify* is the time both tools report after `processed in`. Databases: the public
Kraken 2 "Standard-8" index (`k2_standard_08gb_20240904`, 7.45 GiB hash table) and a small
test database of 44 public RefSeq sequences built with upstream `kraken2-build` (0.20 GiB). Reads:
simulated 150 bp Illumina-like reads (4 M single, 2 M pairs, and 16 M single for the large run).

### GPU (NVIDIA RTX A5000, CUDA 13 library; upstream runs on the same node's CPU)

| Database | Input | Threads | Wall before → after | Speedup | Classify before → after | Throughput | RAM before → after | VRAM |
|---|---|---|---|---|---|---|---|---|
| Standard-8 | 16 M reads | 4 | 35.25 s → 4.12 s | **8.6×** | 30.11 s → 2.35 s (12.8×) | 6.82 M reads/s | 8.13 → 1.30 GB | 8.3 GiB |
| Standard-8 | 16 M reads | 16 | 16.93 s → 2.95 s | **5.7×** | 11.87 s → 1.22 s (9.8×) | 13.15 M reads/s | 8.45 → 2.39 GB | 8.3 GiB |
| Standard-8 | 4 M reads | 4 | 12.81 s → 2.26 s | **5.7×** | 7.46 s → 0.63 s (11.9×) | 6.39 M reads/s | 7.97 → 1.12 GB | 8.3 GiB |
| Standard-8 | 4 M reads | 16 | 8.11 s → 2.00 s | **4.1×** | 3.06 s → 0.36 s (8.6×) | 11.24 M reads/s | 8.29 → 1.56 GB | 8.3 GiB |
| Standard-8 | 2 M pairs | 4 | 12.82 s → 2.42 s | **5.3×** | 7.74 s → 0.71 s (10.9×) | 2.83 M pairs/s | 7.95 → 1.62 GB | 8.3 GiB |
| Standard-8 | 2 M pairs | 16 | 8.27 s → 2.25 s | **3.7×** | 3.22 s → 0.57 s (5.6×) | 3.50 M pairs/s | 8.38 → 2.46 GB | 8.3 GiB |
| test DB | 4 M reads | 4 | 13.34 s → 1.52 s | **8.8×** | 13.17 s → 0.69 s (19.2×) | 5.83 M reads/s | 0.42 → 1.09 GB | 1.1 GiB |
| test DB | 2 M pairs | 4 | 13.32 s → 1.58 s | **8.4×** | 13.15 s → 0.70 s (18.6×) | 2.84 M pairs/s | 0.36 → 1.47 GB | 1.1 GiB |
| test DB | 4 M reads | 16 | 4.73 s → 1.26 s | **3.8×** | 4.55 s → 0.41 s (11.1×) | 9.73 M reads/s | 0.72 → 1.50 GB | 1.1 GiB |

On the GPU about 1.6 s of every Standard-8 run (0.8 s for the test DB) is fixed cost:
CUDA start-up and copying the table into VRAM. The speedup therefore grows with input size. The host keeps no copy of the table
(RAM drops from 8 GB to 1–2.5 GB).

### CPU (`--device cpu` or no GPU; AVX2 dispatch, 2× AMD EPYC 7702)

| Database | Input | Threads | Wall before → after | Speedup | Classify before → after | Throughput | RAM before → after |
|---|---|---|---|---|---|---|---|
| Standard-8 | 4 M reads | 1 | 29.13 s → 7.41 s | **3.9×** | 23.54 s → 6.98 s (3.4×) | 0.57 M reads/s | 7.90 → 7.85 GB |
| Standard-8 | 4 M reads | 8 | 9.10 s → 1.25 s | **7.3×** | 3.38 s → 0.89 s (3.8×) | 4.50 M reads/s | 8.07 → 7.96 GB |
| Standard-8 | 4 M reads | 32 | 6.89 s → 0.62 s | **11.1×** | 1.08 s → 0.27 s (4.0×) | 14.71 M reads/s | 8.70 → 8.20 GB |
| Standard-8 | 2 M pairs | 1 | 30.24 s → 7.52 s | **4.0×** | 24.66 s → 7.11 s (3.5×) | 0.28 M pairs/s | 7.86 → 7.89 GB |
| Standard-8 | 2 M pairs | 8 | 9.31 s → 1.28 s | **7.3×** | 3.56 s → 0.90 s (3.9×) | 2.21 M pairs/s | 8.09 → 8.21 GB |
| Standard-8 | 2 M pairs | 32 | 7.63 s → 0.69 s | **11.1×** | 1.71 s → 0.34 s (5.1×) | 5.92 M pairs/s | 8.90 → 8.58 GB |
| test DB | 4 M reads | 1 | 42.87 s → 9.29 s | **4.6×** | 42.69 s → 9.28 s (4.6×) | 0.43 M reads/s | 0.36 → 0.24 GB |
| test DB | 4 M reads | 8 | 8.27 s → 1.45 s | **5.7×** | 8.06 s → 1.43 s (5.6×) | 2.80 M reads/s | 0.50 → 0.36 GB |
| test DB | 4 M reads | 32 | 2.35 s → 0.52 s | **4.5×** | 2.14 s → 0.48 s (4.5×) | 8.40 M reads/s | 1.16 → 0.65 GB |

On the GPU node's own CPU, `--device cpu` gives 3.6–5.1× (Standard-8, 4 and 16 threads).
With many cores, part of the wall-time gain on Standard-8 is the table load: upstream reads
the 7.45 GiB file with one thread (about 5.8 s), kraken2-fast with parallel `pread` (about 0.35 s
from page cache).

### v0.1.0 → v0.2.0 CPU upgrade (AMD EPYC 7452, 128 MiB hash table @ 60% load, 150 Mbp synthetic reads)

Key changes in `v0.2.0`: conditional second-cache-line prefetch and `PF_DIST=24` with AVX2 first-8-cell early exit in `csrc/k2f_simd.c`, uninitialized-buffer skip + `min_hash == 0` fast path in `lookup_group`, `resolve_tree` fast paths (`hits.len() <= 1`, `required == 0`), two-digit lookup table in `push_u64`, direct `scan_deque_rle` + `const` translation LUTs, `memchr3` ID scan and halved FASTQ arena reserve in `parse_block`, and `Done` output buffer recycling. All outputs are byte-exact vs `v0.1.0` (`1t`, `16t`, `scalar`).

| Input | Threads | Classify v0.1.0 → v0.2.0 | Speedup | Wall v0.1.0 → v0.2.0 | Probe kernel v0.1.0 → v0.2.0 | RSS v0.1.0 → v0.2.0 |
|---|---|---|---|---|---|---|
| SE FASTQ 1 M | 1 | 2.070 s → 1.934 s (profile) | **1.07×** | 2.09 s → 2.42 s* | 0.688 s → 0.566 s (−17.7%) | 161.5 → 161.5 MB |
| SE FASTQ 1 M | 8 | 0.366 s → 0.330 s | **1.11×** | 1.05 s → 0.80 s | 1.215 s → 0.944 s (−22.3%) | 270.9 → 255.6 MB |
| SE FASTQ 1 M | 16 | 0.203 s → 0.189 s | **1.07×** | 1.02 s → 0.61 s | — | 278.0 → 281.9 MB |
| SE FASTA 1 M | 1 | 2.021 s → 1.850 s | **1.09×** | 2.56 s → 2.34 s | — | 165.5 → 165.4 MB |
| SE FASTA 1 M | 8 | 0.373 s → 0.338 s | **1.10×** | 0.82 s → 0.83 s | — | 247.5 → 246.1 MB |
| SE FASTA 1 M | 16 | 0.245 s → 0.214 s | **1.14×** | 0.74 s → 0.77 s | — | 301.8 → 300.9 MB |
| PE FASTQ 500 k | 1 | 2.078 s → 1.896 s | **1.10×** | 2.37 s → 2.07 s | — | 185.0 → 182.9 MB |
| PE FASTQ 500 k | 8 | 0.414 s → 0.322 s | **1.29×** | 0.70 s → 0.58 s | 1.441 s → 0.845 s (−41.4%) | 352.8 → 348.9 MB |
| PE FASTQ 500 k | 16 | 0.261 s → 0.228 s | **1.14×** | 0.53 s → 0.44 s | — | 476.1 → 450.1 MB |

\*Best-of-3 `se_fq_1t` classify was `2.071 s → 2.088 s` on a busy shared node (~77 load avg); the matched profile run was `2.070 s → 1.934 s` (−6.6%).

### v0.2.0 → v0.3.0 CPU upgrade (AMD EPYC 7452, 128 MiB hash table @ 60% load, 150 Mbp synthetic reads)

Key changes in `v0.3.0`: specialized `scan_dna_rle_w5` in `src/scanner.rs` (register shift register replacing stack-array `ring`, branchless RLE emission, deferred toggle XOR, and `SPACED` const specialization), 32-byte aligned AVX2 probing (`probe_avx2_aligned`) plus branch-free `k2f_probe_avx2_nomask` kernel when `minimum_acceptable_hash_value == 0` in `csrc/k2f_simd.c`, raw-pointer `lookup_group` eliminating redundant per-run dedup, split `!quick` `assemble_group`, single-run `call_fragment` fast path in `src/classify.rs`, and fast `strip_end` in `src/reader.rs`. All 12 outputs (SE/PE FASTQ/FASTA/gzip × 1t/8t/16t) are byte-exact vs `v0.2.0` and upstream `kraken2` 2.0.9-beta, with `1t == 8t == 16t` determinism.

| Input | Threads | Classify v0.2.0 → v0.3.0 | vs v0.2.0 | Stock classify | vs stock | RSS v0.2.0 → v0.3.0 |
|---|---|---|---|---|---|---|
| SE FASTQ 1 M | 1 | 2.296 s → 1.510 s | **1.52×** | 9.977 s | **6.61×** | 158.6 → 157.6 MB |
| SE FASTQ 1 M | 8 | 0.327 s → 0.262 s | **1.25×** | 1.782 s | **6.80×** | 255.5 → 253.0 MB |
| SE FASTQ 1 M | 16 | 0.187 s → 0.156 s | **1.20×** | 0.980 s | **6.28×** | 275.9 → 274.2 MB |
| SE FASTA 1 M | 1 | 1.860 s → 1.451 s | **1.28×** | 9.679 s | **6.67×** | 160.3 → 161.1 MB |
| SE FASTA 1 M | 8 | 0.339 s → 0.273 s | **1.24×** | 1.808 s | **6.62×** | 243.0 → 240.5 MB |
| SE FASTA 1 M | 16 | 0.219 s → 0.176 s | **1.24×** | 1.046 s | **5.94×** | 290.1 → 286.7 MB |
| PE FASTQ 500 k | 1 | 1.731 s → 1.405 s | **1.23×** | 9.309 s | **6.63×** | 178.3 → 179.0 MB |
| PE FASTQ 500 k | 8 | 0.315 s → 0.231 s | **1.36×** | 1.563 s | **6.77×** | 342.0 → 333.0 MB |
| PE FASTQ 500 k | 16 | 0.216 s → 0.162 s | **1.33×** | 1.055 s | **6.51×** | 484.0 → 405.9 MB |
| SE FASTQ.gz 1 M | 1 | 2.028 s → 1.508 s | **1.34×** | 11.520 s | **7.64×** | 145.2 → 146.2 MB |
| SE FASTQ.gz 1 M | 8 | 0.566 s → 0.556 s | **1.02×** | 2.321 s | **4.17×** | 176.9 → 175.1 MB |
| SE FASTQ.gz 1 M | 16 | 0.569 s → 0.595 s | 0.96×* | 2.030 s | **3.41×** | 204.1 → 198.5 MB |

\*Single-member gzip decompression (~0.56 s single-threaded `zlib-rs` inflate) dominates 8t/16t `se_gz`. Median of 3 runs on a shared node (~80–88 load avg). Per-stage `se_fq_1t` profile: `scan` 0.820 s → 0.519 s (−36.7%), `probe` 0.784 s → 0.683 s (−12.9%), `assemble` 0.156 s → 0.088 s (−43.6%).

**Not 100×.** Upstream is already a tight C++ hash-probe loop; the per-read work left is
memory-bound probing of a multi-GB table and a k-mer scan of about 10 cycles per base.
kraken2-fast removes the locks, per-read allocation, the serial table load and repeated
probes, and moves the scan and probes to the GPU, which gives the 4–19× classify speedups above.
Going further would need a different index layout, which would break byte-identical output
and compatibility with existing `.k2d` files.

## Drop-in usage

The command line is the upstream `kraken2` command line:

```bash
kraken2-fast --db /path/to/k2db --threads 16 \
    --report sample.kreport --output sample.kraken \
    --paired --classified-out 'sample_c#.fq' --unclassified-out 'sample_u#.fq' \
    sample_R1.fq.gz sample_R2.fq.gz
```

Every upstream flag works with the same spelling, abbreviations and error messages:
`--db`, `--threads`, `--quick`, `--unclassified-out`, `--classified-out`,
`--output`, `--confidence`, `--minimum-base-quality`, `--report`,
`--use-mpa-style`, `--report-zero-counts`, `--memory-mapping`, `--paired`,
`--use-names`, `--gzip-compressed`, `--bzip2-compressed`, `--minimum-hit-groups`,
`--help`, `--version`. `KRAKEN2_DB_PATH`, `KRAKEN2_DEFAULT_DB` and
`KRAKEN2_NUM_THREADS` behave as upstream. Input compression is detected from the
first file's magic bytes, as upstream does.

To keep existing scripts unchanged, put `wrappers/` (or a copy of
`wrappers/kraken2`) on `PATH`. It runs kraken2-fast from `$KRAKEN2_FAST_BIN`,
from its own directory, from `../bin`, or from `PATH`, in that order. `wrappers/classify`
does the same for the native `classify` getopt syntax.

Options added by kraken2-fast:

| Option | Meaning |
|---|---|
| `--device auto\|cuda\|cpu` | `auto` (default) uses a GPU when the hash table fits in free VRAM, else the CPU; `cuda` fails if no GPU can be used |
| `--gpu NUM` | CUDA device index (default: the device with the most free memory) |
| `--info` | print database, CPU SIMD level and GPU/CUDA library information, then exit |

Environment:

| Variable | Effect |
|---|---|
| `CUDA_VISIBLE_DEVICES=""` | hides all GPUs; the CPU engine runs without touching the CUDA driver |
| `KRAKEN2_FAST_SIMD=scalar\|avx2\|avx512` | cap the CPU SIMD level (never above what CPUID reports) |
| `KRAKEN2_FAST_CUDA_LIB=/path/lib.so` | use this CUDA kernel library first |
| `KRAKEN2_FAST_GPU_MEM_LIMIT=<GiB>` | treat the GPU as having at most this much free memory (tests the fallback) |
| `KRAKEN2_FAST_QUIET=1` | do not print the one-line engine note to stderr |
| `KRAKEN2_FAST_PROFILE=1` | print per-stage thread-seconds at exit |
| `KRAKEN2_FAST_NO_MMAP_INPUT=1` | read plain input files through the streaming reader instead of mmap |

The engine note goes to stderr after `Loading database information... done.`, e.g.
`kraken2-fast: CUDA device 0 (NVIDIA RTX A5000, cu13), hash table 7.43 GiB resident in VRAM`
or `kraken2-fast: CPU (AVX2); GPU not used: CUDA_VISIBLE_DEVICES is empty`.

The C ABI (`include/kraken2_fast.h`, `libkraken2_fast.so`) classifies single reads or pairs
from other programs: `k2f_open`, `k2f_classify`, `k2f_close`.

## How it is faster

The upstream classifier, for each read, encodes and scans the read one k-mer at a time, looks up
each new minimizer in the hash table (a dependent cache miss), and builds per-read maps
and strings. All threads share one input lock and one output lock.

kraken2-fast keeps upstream's arithmetic and changes how the work is organized:

- **Input.** Plain files are memory-mapped. The reader thread only finds block
  boundaries, using the exact upstream `LoadBlock`/`LoadBatch` rules including
  their end-of-file quirks. Workers copy and parse their blocks in parallel.
  Compressed input and pipes go through a streaming reader with the same
  `std::istream` semantics.
- **Minimizers.** Each read is scanned once with a rolling 2-bit encoding, a rolling
  reverse complement and a fixed-width window minimum (a shift register for
  w ≤ 8, a monotone deque otherwise). The output is run-length encoded, so
  repeated minimizers are looked up once.
- **Hash probes.** Lookups are batched across thousands of reads and
  software-prefetched 16 probes ahead. Each probe checks a 16-cell window with
  one AVX-512 compare (two with AVX2), and the modulo is a precomputed
  multiply-shift. The table is read with parallel `pread` into huge-page
  memory.
- **Calls.** Taxon scoring, the tree resolution and the confidence test work on the run-length
  hit list. Output lines are formatted directly into per-batch byte buffers, and
  an ordered writer keeps upstream's output order.
- **GPU.** The hash table is copied once into VRAM, streamed from the file in
  double-buffered pieces. One CUDA thread per read does encoding, minimizers,
  MurmurHash3, probes and run-length encoding. Only the compacted runs come
  back over PCIe. Several host slots with pinned buffers and their own streams
  keep the copies and kernels overlapped.
- **Fallback.** No GPU, no CUDA driver, a table larger than free VRAM, protein
  databases, or `--device cpu` all select the CPU engine. The output is the same
  either way.

## Limits and known differences

- **When the GPU pays off.** Copying the hash table into VRAM costs about 1.6 s per
  run for an 8 GB database on an RTX A5000 (CUDA start-up plus the PCIe upload). On a few
  million reads with many CPU cores, `--device cpu` can finish first; on large inputs
  or few cores the GPU wins. `--device auto` always picks the GPU when the table fits,
  so on a many-core node with small inputs use `--device cpu`.
- **Very long sequences.** One GPU call holds at most 32 Mi bases. A single sequence
  longer than that (a whole chromosome) is classified by the CPU engine inside a GPU
  run, with identical output.
- **Single block size.** A single input block above 4 GiB (one FASTA record longer
  than 4 Gbp) is rejected with an error.
- **Messages.** Error and warning text is upstream's, but kraken2-fast prints its own
  program name (`kraken2-fast:` rather than `kraken2:`). Exit codes match. When
  upstream prints `Loading database information...` and an error both to stderr,
  the order of those two lines can differ.
- **Scope.** Only the classifier is reimplemented. Build databases with upstream
  `kraken2-build`. Both nucleotide and protein (translated search) databases are
  read; protein databases always use the CPU engine.

## Requirements & build

- Linux x86-64. Runtime dependencies: `libc` and `libgcc_s` only (`ldd`-checked).
- Optional NVIDIA driver for CUDA 12 or 13 (compute capability 7.5 and newer).
- Build: Rust ≥ 1.80, a C compiler, and for the GPU libraries the CUDA 13 and/or 12 toolkits.

```bash
cargo build --release                      # target/release/kraken2-fast + libkraken2_fast.so
scripts/build_cuda.sh target/release       # libkraken2fast_cuda.so (CUDA 13) + _cu12.so (CUDA 12)
cargo test --release                       # unit, sort-order and end-to-end tests
```

The CUDA libraries are found next to the binary, in `../lib`, or through
`KRAKEN2_FAST_CUDA_LIB`. The CUDA 13 library is tried first, then CUDA 12.

Verification scripts: `scripts/parity.sh` (43-case byte-for-byte matrix against
upstream), `scripts/bench.sh` (matched benchmarks), `scripts/slurm_gpu_eval.sh`
(GPU parity/benchmarks as a Slurm job), and `tools/` (public test-database
genome list and read simulator).

## License

MIT, like upstream Kraken 2. See `LICENSE`.
