# kmc-fast

> **Original Tool & Scientific Credit**
> - **Original Tool:** [KMC 3](https://github.com/refresh-bio/KMC) (*Fast and frugal disk-based k-mer counter*, `kmc`, `kmc_dump`, `kmc_tools`)
> - **Original Authors:** Marek Kokot, Maciej Długosz, Sebastian Deorowicz, Szymon Grabowski, and Agnieszka Debudaj-Grabysz
> - **Papers:**
>   - Marek Kokot, Maciej Długosz, and Sebastian Deorowicz, *"KMC 3: counting and manipulating k-mer statistics"*, **Bioinformatics** 2017, **33**(17):2759–2761 ([doi:10.1093/bioinformatics/btx304](https://doi.org/10.1093/bioinformatics/btx304)).
>   - Sebastian Deorowicz, Marek Kokot, Szymon Grabowski, and Agnieszka Debudaj-Grabysz, *"KMC 2: fast and resource-frugal k-mer counting"*, **Bioinformatics** 2015, **31**(10):1569–1576 ([doi:10.1093/bioinformatics/btv022](https://doi.org/10.1093/bioinformatics/btv022)).
> - **Upstream License:** GNU General Public License v3.0 (KMC 3.0.0). This clean-room native implementation is licensed under the MIT License.
> - *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Kokot, Długosz & Deorowicz (2017) and Deorowicz et al. (2015)!*

`kmc-fast` is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **KMC 3 (`kmc`, `kmc_dump`, `kmc_tools`)** for high-throughput DNA k-mer counting, dumping, histogramming, and set algebra.

## Highlights

- **Full 3-Entry Drop-In CLI (`kmc`, `kmc_dump`, `kmc_tools`):** Single native binary dispatches by `argv[0]` (via thin `wrappers/{kmc,kmc_dump,kmc_tools}`) or `--tool kmc|kmc_dump|kmc_tools`. Supports `-k1..64` (default `25`), `-ci` (default `2`), `-cs` (default `255`), `-cx` (default `1e9`), `-b` (non-canonical; canonical ON by default), `-fa`/`-fm`/`-fq` (FASTQ default), `-m`, `-sm`, `-r`, `-t`, `-v`, native `.gz` auto-detect (zero `libz` link), `@file_list`, `kmc_dump [-ci/-cx]`, and `kmc_tools` (`simple` with `intersect`/`union`/`kmers_subtract`/`counters_subtract`/`reverse_kmers_subtract`/`reverse_counters_subtract` and `-ocmin`/`-ocmax`/`-ocsum`/`-ocdiff`/`-ocleft`/`-ocright`; `transform` with `histogram`/`dump [-s]`/`sort`/`reduce`/`compact`; and `info`).
- **Pure CPU by Default (`0 MiB` VRAM):** Runs on CPU (`--device cpu`) by default with zero CUDA or NVIDIA shared library opens (`LD_DEBUG=libs` verified clean). Runtime CPUID selects AVX-512BW, AVX2, or scalar C11 register-bitmask 2-bit DNA encoding feeding 256-bucket cache-resident open-addressing hash tables and parallel SoA LSD radix sorting — eliminating temporary disk spill overhead.
- **Opt-In Dual CUDA 13 / CUDA 12 Acceleration:** Pass `--device gpu`, `--gpu 1`, or `--device auto` to offload k-mer extraction, lock-free open-addressing hash counting, and `-ci`/`-cx`/`-cs` compaction directly onto GPU via runtime `dlopen` of `libkmc_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libkmc_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + `compute_90` PTX), producing 100% bit-for-bit identical `.kmc_pre`/`.kmc_suf` databases to CPU.
- **Minimal Dynamic Linking:** Binary links only `libc.so.6` and `libgcc_s.so.1` (no `libstdc++`, no `libcudart`, no `libz`); optional CUDA `.so` libraries link only `libc.so.6`.

## Database Format (`KMCF` v1)

`kmc-fast` writes paired `<prefix>.kmc_pre` and `<prefix>.kmc_suf` files in a compact, strictly lexicographically sorted, deterministic binary format (`KMCF` v1):

- **`<prefix>.kmc_pre` (2,136 bytes):** 80-byte little-endian header (magic `KMCF`, version `1`, `k`, canonical/width flags, `min_count`, `max_count`, `max_counter`, `distinct_kmers`, `total_kmers`, `below_min`, `above_max`) plus a 257-entry cumulative 256-bucket prefix offset table. No timestamps or volatile metadata are stored, ensuring identical SHA-256 checksums across thread counts, SIMD ISAs, and CPU/GPU backends.
- **`<prefix>.kmc_suf`:** 16-byte header (`KMCS`) followed by strictly ascending 2-bit k-mer keys (`u64` for `k <= 31`, `u128` for `32 <= k <= 64`) and contiguous counts (`u32` or `u64`). Because k-mers are already globally lexicographically sorted, `kmc_dump` matches stock `kmc_tools transform <db> dump -s` 100% byte-for-byte, `histogram` scans counts without decoding keys, and `kmc_tools simple` executes a parallel 256-bucket `O(N + M)` two-pointer sorted merge.

## v0.2.0 Optimizations (Before -> After vs v0.1.0)

`v0.2.0` adds zero-fill-free SIMD extraction (`clear`/`reserve`/`set_len`), single-pass multi-byte histogram SoA LSD radix sorting with hoisted per-worker scratch buffers, 2-digit decimal LUT formatting, 32-bit quad-base decoding, portable 8-byte SWAR newline scanning, hoisted `canonical` branches in C11 AVX2/AVX-512 kernels, 8-ahead software prefetching for wide `k=32..64` hash tables, format-aware wave sizing (`16 MiB` FASTA / `64 MiB` FASTQ) with input-size table pre-sizing, and coarse-wave parallel `kmc_dump`.

Measured interleaved (best of 2) on synthetic DNA benchmarks (50.5 MB FASTA with 3.96M distinct `-ci2` 25-mers and 3.96M distinct 35-mers; 187.7 MB FASTQ with 11.79M distinct `-ci2` 25-mers; `kmc_dump` to `/dev/null`), pure CPU default (`--device cpu`, 0 MiB VRAM):

```text
Benchmark          Mode      Speedup (CPU / Wall)   Time v0.1.0 -> v0.2.0 (CPU | Wall)      RSS v0.1.0 -> v0.2.0          Parity
-----------------  --------  ---------------------  --------------------------------------  ----------------------------  ----------------
FASTA k=25 (50MB)  CPU 1t    1.31x / 1.13x          1.41s -> 1.08s | 2.56s -> 2.27s         855.0 MiB -> 366.0 MiB        100% bit-exact
FASTA k=25 (50MB)  CPU 8t    1.00x / 0.89x          1.85s -> 1.85s | 1.13s -> 1.27s         879.0 MiB -> 387.0 MiB        100% bit-exact
FASTA k=25 (50MB)  CPU 16t   1.19x / 1.04x          2.46s -> 2.07s | 2.28s -> 2.20s         904.0 MiB -> 379.0 MiB        100% bit-exact
FASTQ k=25 (188MB) CPU 1t    1.12x / 0.95x          2.74s -> 2.45s | 4.75s -> 5.02s         829.0 MiB -> 912.0 MiB        100% bit-exact
FASTQ k=25 (188MB) CPU 16t   0.79x / 1.16x          3.31s -> 4.19s | 2.61s -> 2.25s         898.0 MiB -> 978.0 MiB        100% bit-exact
FASTA k=35 (50MB)  CPU 1t    1.03x / 0.99x          2.34s -> 2.27s | 3.49s -> 3.52s         785.0 MiB -> 635.0 MiB        100% bit-exact
FASTA k=35 (50MB)  CPU 16t   0.95x / 1.32x          3.75s -> 3.96s | 1.91s -> 1.45s         835.0 MiB -> 698.0 MiB        100% bit-exact
kmc_dump (3.96M)   CPU 1t    1.43x / 1.43x          0.10s -> 0.07s | 0.10s -> 0.07s          51.0 MiB ->  51.0 MiB        100% byte-exact
kmc_dump (3.96M)   CPU 16t   5.74x / 3.50x          1.09s -> 0.19s | 0.14s -> 0.04s          33.0 MiB -> 154.0 MiB        100% byte-exact
```

## Benchmarks (Before -> After vs Stock KMC 3.0.0)

Measured head-to-head against unmodified KMC 3.0.0 (`k=25`, `-cs255`, canonical default, node-local scratch I/O) on real microbial genomes, a 111.3 Mbp metagenome FASTA, and 1M / 3M x 150 bp FASTQ read cohorts:
- **Small genomes (`-ci1 -fm`):** *Aquifex aeolicus* VF5 (1.55 Mbp, 1.54M distinct 25-mers) and *Methanobrevibacter ruminantium* M1 (2.94 Mbp, 2.89M distinct 25-mers).
- **Large metagenome (`-ci2 -fm`):** 100-contig microbial metagenome (111.3 Mbp, 24.92M distinct 25-mers).
- **Large read sets (`-ci2 -fq`):** 1M x 150 bp reads (301 MB, 150 Mbp, 2.49M distinct) and 3M x 150 bp reads (903 MB, 450 Mbp, 4.03M distinct).

```text
Dataset (k=25)         Mode                                  Speedup        Time (Before -> After)      RAM / VRAM (Before -> After)               Parity
---------------------  ------------------------------------  -------------  --------------------------  -----------------------------------------  ----------------
A. aeolicus (1.55Mbp)  CPU 1t  (default --device cpu, AVX2)  12.1x          1.82s -> 0.15s                42.4 MiB ->   58.0 MiB (0 MiB VRAM)      100% exact
A. aeolicus (1.55Mbp)  CPU 16t (default --device cpu, AVX2)  42.6x          2.13s -> 0.05s                48.0 MiB ->   59.0 MiB (0 MiB VRAM)      100% exact
M. ruminant. (2.94Mbp) CPU 1t  (default --device cpu, AVX2)  7.0x           1.90s -> 0.27s                41.9 MiB ->  107.0 MiB (0 MiB VRAM)      100% exact
M. ruminant. (2.94Mbp) CPU 16t (default --device cpu, AVX2)  21.6x          1.73s -> 0.08s                50.0 MiB ->  109.0 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  CPU 1t  (default --device cpu, AVX2)  2.0x           8.71s -> 4.41s               379.0 MiB -> 1216.8 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  CPU 16t (default --device cpu, AVX2)  3.4x           3.10s -> 0.91s               368.3 MiB -> 1267.5 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  GPU opt-in (NVIDIA L40, CU13 / CU12)  2.9x / 3.7x    8.71s -> 2.97s / 2.37s       379.0 MiB ->  936.4 MiB (2316 MiB VRAM)   100% bit-exact
Metagenome (111.3Mbp)  GPU opt-in (RTX A5000, CU13 / CU12)   2.6x / 2.5x    8.71s -> 3.36s / 3.51s       379.0 MiB ->  957.9 MiB (2094 MiB VRAM)   100% bit-exact
FASTQ 1M (150Mbp)      CPU 1t  (default --device cpu, AVX2)  3.9x           9.69s -> 2.51s               977.7 MiB ->  775.0 MiB (0 MiB VRAM)      100% exact
FASTQ 1M (150Mbp)      CPU 16t (default --device cpu, AVX2)  7.9x           3.07s -> 0.39s               977.3 MiB ->  803.1 MiB (0 MiB VRAM)      100% exact
FASTQ 1M (150Mbp)      GPU opt-in (NVIDIA L40, CU13 / CU12)  6.9x / 6.8x    9.69s -> 1.41s / 1.43s       977.7 MiB ->  616.8 MiB (2028 MiB VRAM)   100% bit-exact
FASTQ 1M (150Mbp)      GPU opt-in (RTX A5000, CU13 / CU12)   7.8x / 7.8x    9.69s -> 1.25s / 1.24s       977.7 MiB ->  636.6 MiB (1924 MiB VRAM)   100% bit-exact
FASTQ 3M (450Mbp)      CPU 1t  (default --device cpu, AVX2)  3.0x           22.36s -> 7.53s             1942.3 MiB -> 1769.9 MiB (0 MiB VRAM)      100% exact
FASTQ 3M (450Mbp)      CPU 16t (default --device cpu, AVX2)  4.9x           4.15s -> 0.85s              1762.0 MiB -> 1844.0 MiB (0 MiB VRAM)      100% exact
FASTQ 3M (450Mbp)      GPU opt-in (NVIDIA L40, CU13 / CU12)  5.5x / 7.8x    22.36s -> 4.08s / 2.85s     1942.3 MiB -> 1405.2 MiB (2028 MiB VRAM)   100% bit-exact
FASTQ 3M (450Mbp)      GPU opt-in (RTX A5000, CU13 / CU12)   9.1x / 8.7x    22.36s -> 2.47s / 2.57s     1942.3 MiB -> 1427.0 MiB (1806/2086 MiB)   100% bit-exact
kmc_dump (24.9M)       CPU 16t (sorted dump vs stock dump)   2.2x           2.20s -> 1.01s                58.0 MiB ->  384.0 MiB (0 MiB VRAM)      100% exact
transform histogram    CPU 16t (24.9M distinct counts)       26.0x          0.26s -> 0.01s                37.0 MiB ->   83.0 MiB (0 MiB VRAM)      100% exact
simple intersect       CPU 16t (24.9M vs 2.5M -> 2.1M)       15.3x          1.07s -> 0.07s               792.3 MiB ->  328.0 MiB (0 MiB VRAM)      100% exact
simple union           CPU 16t (24.9M vs 2.5M -> 25.3M)      2.6x           1.04s -> 0.40s               816.2 MiB ->  604.3 MiB (0 MiB VRAM)      100% exact
simple kmers_subtract  CPU 16t (24.9M vs 2.5M -> 22.9M)      2.8x           1.04s -> 0.37s               818.8 MiB ->  577.8 MiB (0 MiB VRAM)      100% exact
```

*CPU benchmarks measured on AMD EPYC 7452 (`--device cpu`, default). GPU wall times include one-shot CUDA driver initialization (~400–600 ms) and compare against stock KMC 3.0.0 `-t1` (and also beat stock KMC `-t16` by 1.3x–2.5x on 111–450 Mbp datasets while using less host RAM). Default multi-threaded CPU SIMD mode is fastest overall and uses 0 MiB VRAM.*

## Determinism & Parity Verification

Verified 100.00% exact agreement (`diff=0`) against stock KMC 3.0.0 across:
- `kmc` (`k=21`, `k=25`, `k=31`, and wide `k=35`; canonical default and `-b` non-canonical; `-ci1`/`-ci2`; `-cs10`/`-cs255`/`-cs65535`; `-cx50`; `.fa`, `.fq`, `.fa.gz`, `.fq.gz`, and `@file_list`)
- `kmc_dump` (full and `-ci`/`-cx` filtered, matching stock `kmc_tools transform <db> dump -s` byte-for-byte)
- `kmc_tools simple` (`intersect` with all `-ocmin`/`-ocmax`/`-ocsum`/`-ocdiff`/`-ocleft`/`-ocright`, `union`, `kmers_subtract`, `counters_subtract`, `reverse_kmers_subtract`, `reverse_counters_subtract`)
- `kmc_tools transform` (`histogram` default and `-ci`/`-cx`, `dump -s`, `reduce`, `compact`)
- 100% bit-exact SHA-256 checksums on both `.kmc_pre` and `.kmc_suf` across CPU `-t1`, `-t16`, `--simd scalar`, `--simd avx2`, cgroup oversubscription (`taskset -c 0 -t8`), `CUDA_VISIBLE_DEVICES="" --device auto`, and GPU NVIDIA L40 + NVIDIA RTX A5000 across both CUDA 13 and CUDA 12 libraries

## Drop-In Usage

```bash
# Identical to stock KMC 3.0.0 (pure CPU SIMD by default, 0 MiB VRAM)
kmc -k25 -m12 -t16 -ci2 -cs255 reads.fq.gz sample_db ./work_dir
kmc -k31 -fm -ci1 -b genome.fa genome_db ./work_dir
kmc -k25 -fq @files.lst combined_db ./work_dir

# Dump sorted <kmer>\t<count>
kmc_dump -ci2 -cx1000 sample_db kmers.tsv

# Set algebra and transforms
kmc_tools -t16 simple db1 db2 intersect db_int -ocmin
kmc_tools -t16 simple db1 db2 union db_union
kmc_tools -t16 simple db1 db2 kmers_subtract db_only1
kmc_tools -t16 transform sample_db histogram histo.txt -ci1 -cx1000
kmc_tools -t16 transform sample_db reduce filtered_db -ci5 -cx500
kmc_tools info sample_db

# Opt into GPU acceleration (CUDA 13 or CUDA 12 via dlopen)
kmc -k25 -t16 --device gpu reads.fq sample_db ./work_dir
kmc -k25 -t16 --device auto reads.fq sample_db ./work_dir
```

## Build from Source

Requires only Rust (`rustc` / `cargo`, zero external crates) and a C11 compiler (`gcc` or `clang`):

```bash
cargo test
cargo build --release
```

To build the optional dual CUDA 13 and CUDA 12 runtime-loaded shared libraries:

```bash
./scripts/build_cuda.sh ./dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

Override the CUDA library path at runtime with `KMC_FAST_CUDA_LIB=/path/to/libkmc_fast_cuda.so`.
