# jellyfish-fast

> **Original Tool & Scientific Credit**
> - **Original Tool:** [Jellyfish 2.3.0](https://github.com/gmarcais/Jellyfish) (*A fast, multi-threaded k-mer counter*)
> - **Original Authors:** Guillaume Marçais and Carl Kingsford
> - **Paper:** Guillaume Marçais and Carl Kingsford, *"A fast, lock-free approach for efficient parallel counting of occurrences of k-mers"*, **Bioinformatics** 2011, **27**(6):764–770 ([doi:10.1093/bioinformatics/btr011](https://doi.org/10.1093/bioinformatics/btr011)).
> - **Upstream License:** GNU General Public License v3.0 (Jellyfish 2.3.0). This clean-room native rewrite is licensed under the MIT License.
> - *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Marçais & Kingsford (2011) and Jellyfish!*

`jellyfish-fast` is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **Jellyfish 2.3.0** for high-throughput DNA k-mer counting and querying.

## Highlights

- **Drop-In Jellyfish 2.3.0 Subcommand & CLI Parity:** Supports `count`, `dump`, `histo`, `stats`, `query`, `merge`, and `info` with matching flags (`-m/--mer-len 1..31`, `-s/--size` with K/M/G suffix, `-t/--threads`, `-C/--canonical`, `-o/--output`, `-L/--lower-count`, `-U/--upper-count`, `-Q/--min-qual-char`, `--quality-start`, `--min-quality`, `--if`, `--text`, `-c/--column`, `--tab`, `-l/-h/-i/-f` for `histo`, `-s/-i` for `query`, `-m/-M/-j` for `merge`), plus transparent multi-file FASTA, FASTQ, native gzip (`.fa.gz`/`.fq.gz`, zero `libz` link), and `/dev/stdin` input.
- **Pure CPU by Default (`0 MiB` VRAM):** Runs on CPU (`--device cpu`) by default with zero CUDA or NVIDIA shared library opens (`LD_DEBUG=libs` clean). Runtime CPUID selects AVX-512BW, AVX2, or scalar C11 2-bit DNA encoding and feeds lock-free 256-partition L2/L3-cache-resident hash tables with parallel SoA LSD radix sorting.
- **Opt-In Dual CUDA 13 / CUDA 12 Acceleration:** Pass `--device gpu`, `--gpu 1`, or `--device auto` to offload k-mer extraction and lock-free open-addressing hash counting to GPU via runtime `dlopen` of `libjellyfish_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libjellyfish_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + `compute_90` PTX), producing 100% bit-for-bit identical databases to CPU.
- **Minimal Dynamic Linking:** Binary links only `libc.so.6` and `libgcc_s.so.1` (no `libstdc++`, no `libcudart`, no `libz`); CUDA backend `.so` libraries link only `libc.so.6`.

## Database Format (`JFST` v1)

`jellyfish-fast` writes a compact, strictly sorted, deterministic binary database (`JFST` v1) for instant memory-mapped downstream operations:

- **64-byte little-endian header:** magic `JFST`, version `1`, `k` (`1..31`), flags (`bit 0` = canonical `-C`, `bit 1` = 64-bit counts when `max_count > 2^32 - 1`), and exact precomputed summary statistics (`distinct`, `total`, `unique`, `max_count`). No timestamps, hostnames, or volatile metadata are stored, ensuring identical SHA-256 checksums across thread counts, SIMD ISAs, and CPU/GPU backends.
- **SoA payload:** strictly ascending `u64` 2-bit k-mer keys (`A=0, C=1, G=2, T=3`) followed by contiguous `u32` (or `u64`) counts. This enables `O(1)` `stats`, cache-dense `O(log N)` binary search `query`, streaming `histo`/`dump`/`merge`, and zero-copy sequential writes. Note that `JFST` v1 files are consumed by `jellyfish-fast` subcommands (`dump`, `histo`, `stats`, `query`, `merge`, `info`) rather than stock Jellyfish 2.3.0's internal hash file format; use `dump -c` or `count --text` for plain-text interchange.

## Benchmarks (Before -> After vs Stock Jellyfish 2.3.0)

Measured head-to-head against unmodified Jellyfish 2.3.0 (`k=21 -C`, node-local scratch I/O) on real microbial genomes and metagenome/read cohorts:
- **Small genomes:** *Aquifex aeolicus* VF5 (1.55 Mbp, 1.54M distinct 21-mers) and *Methanobrevibacter ruminantium* M1 (2.94 Mbp, 2.88M distinct 21-mers).
- **Large metagenome (FASTA):** 100-contig microbial metagenome (111.3 Mbp, 24.88M distinct 21-mers).
- **Large read sets (FASTQ):** 1M x 150 bp reads (301 MB, 150 Mbp, 8.93M distinct) and 3M x 150 bp reads (903 MB, 450 Mbp).

```text
Dataset (k=21 -C)      Mode                                  Speedup        Time (Before -> After)      RAM / VRAM (Before -> After)              Parity
---------------------  ------------------------------------  -------------  --------------------------  ----------------------------------------  ----------------
A. aeolicus (1.55Mbp)  CPU 1t  (default --device cpu, AVX2)  4.8x           0.67s -> 0.14s               35.0 MiB ->   58.0 MiB (0 MiB VRAM)      100% exact
A. aeolicus (1.55Mbp)  CPU 16t (default --device cpu, AVX2)  1.5x           0.09s -> 0.06s               40.0 MiB ->   58.0 MiB (0 MiB VRAM)      100% exact
M. ruminant. (2.94Mbp) CPU 1t  (default --device cpu, AVX2)  4.7x           1.23s -> 0.26s               35.0 MiB ->  108.0 MiB (0 MiB VRAM)      100% exact
M. ruminant. (2.94Mbp) CPU 16t (default --device cpu, AVX2)  1.6x           0.14s -> 0.09s               37.0 MiB ->  108.0 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  CPU 1t  (default --device cpu, AVX2)  7.5x           28.69s -> 3.82s             496.0 MiB -> 1217.0 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  CPU 16t (default --device cpu, AVX2)  3.1x           2.75s -> 0.88s              498.0 MiB -> 1309.0 MiB (0 MiB VRAM)      100% exact
Metagenome (111.3Mbp)  GPU opt-in (NVIDIA L40, CU13 / CU12)  10.6x / 11.3x  28.69s -> 2.70s / 2.53s     496.0 MiB ->  946.1 MiB (2028 MiB VRAM)   100% bit-exact
Metagenome (111.3Mbp)  GPU opt-in (RTX A5000, CU13 / CU12)   8.4x / 8.7x    28.69s -> 3.43s / 3.30s     496.0 MiB ->  952.2 MiB (1806 MiB VRAM)   100% bit-exact
FASTQ 1M (150Mbp)      CPU 1t  (default --device cpu, AVX2)  10.9x          28.22s -> 2.59s             495.0 MiB ->  747.3 MiB (0 MiB VRAM)      100% exact
FASTQ 1M (150Mbp)      CPU 16t (default --device cpu, AVX2)  5.6x           3.04s -> 0.54s              497.0 MiB ->  767.3 MiB (0 MiB VRAM)      100% exact
FASTQ 1M (150Mbp)      GPU opt-in (NVIDIA L40, CU13 / CU12)  15.5x (vs 1t)  28.22s -> 1.82s / 1.98s     495.0 MiB ->  760.3 MiB (2028 MiB VRAM)   100% bit-exact
FASTQ 1M (150Mbp)      GPU opt-in (RTX A5000, CU13 / CU12)   18.4x (vs 1t)  28.22s -> 1.53s / 1.94s     495.0 MiB ->  769.3 MiB (1806 MiB VRAM)   100% bit-exact
FASTQ 3M (450Mbp)      CPU 1t  (default --device cpu, AVX2)  10.1x          83.89s -> 8.28s             495.0 MiB -> 1705.0 MiB (0 MiB VRAM)      100% exact
FASTQ 3M (450Mbp)      CPU 16t (default --device cpu, AVX2)  6.5x           8.94s -> 1.37s              499.0 MiB -> 1751.3 MiB (0 MiB VRAM)      100% exact
FASTQ 3M (450Mbp)      GPU opt-in (NVIDIA L40, CU13 / CU12)  20.4x (vs 1t)  83.89s -> 4.26s / 3.98s     495.0 MiB -> 1694.2 MiB (2028 MiB VRAM)   100% bit-exact
FASTQ 3M (450Mbp)      GPU opt-in (RTX A5000, CU13 / CU12)   22.7x (vs 1t)  83.89s -> 3.69s / 3.95s     495.0 MiB -> 1697.5 MiB (1806 MiB VRAM)   100% bit-exact
Subcmd stats (24.9M)   CPU (O(1) JFST header read)           >100x          0.97s -> 0.00s                3.0 MiB ->    1.0 MiB (0 MiB VRAM)      100% exact
Subcmd histo -t 16     CPU (24.9M distinct counts)           48.0x          0.96s -> 0.02s                3.0 MiB ->   83.0 MiB (0 MiB VRAM)      100% exact
Subcmd merge (33.8M)   CPU (K-way streaming merge)           4.3x           5.62s -> 1.30s                3.0 MiB ->  878.0 MiB (0 MiB VRAM)      100% exact
```

*CPU benchmarks measured on AMD EPYC 7452 (`--device cpu`, default). GPU wall times include one-shot CUDA driver context initialization (~400–600 ms) and compare against stock Jellyfish 2.3.0 `-t 1` (and also beat stock `-t 16` by 1.7x–2.4x on 150–450 Mbp read sets). Multi-threaded CPU SIMD mode is fastest on typical datasets and uses 0 MiB VRAM.*

## v0.2.0 vs v0.1.0 (Measured Head-to-Head, Pure CPU)

Measured back-to-back on synthetic 50 Mbp FASTA (50 contigs) and 1M x 150 bp FASTQ (15.25M distinct 21-mers, 130M total, `k=21 -C`, `/dev/null` output to isolate CPU/memory):

```text
Operation (k=21 -C)      Speedup        Time (v0.1.0 -> v0.2.0)   RSS (v0.1.0 -> v0.2.0)         Parity
-----------------------  -------------  ------------------------  -----------------------------  ----------------
count FASTA 1t (50Mbp)   0.97x          2.44s -> 2.52s            1140.0 MiB ->  855.1 MiB (-25%) 100% byte-exact
count FASTA 8t (50Mbp)   1.04x          0.56s -> 0.54s            1171.2 MiB ->  900.1 MiB (-23%) 100% byte-exact
count FASTA 16t (50Mbp)  1.20x          0.49s -> 0.41s            1198.3 MiB ->  913.9 MiB (-24%) 100% byte-exact
count FASTQ 1t (150Mbp)  0.85x          3.25s -> 3.82s             928.0 MiB ->  772.0 MiB (-17%) 100% byte-exact
count FASTQ 8t (150Mbp)  0.87x          0.60s -> 0.69s             952.0 MiB ->  793.0 MiB (-17%) 100% byte-exact
count FASTQ 16t (150Mbp) 0.85x          0.45s -> 0.53s             983.0 MiB ->  797.2 MiB (-19%) 100% byte-exact
dump -c (FASTA DB)       3.25x          1.30s -> 0.40s             290.0 MiB ->  291.0 MiB (0 MiB VRAM) 100% byte-exact
histo -t 1 (15.3M)       1.14x          0.08s -> 0.07s              59.0 MiB ->   60.0 MiB (0 MiB VRAM) 100% byte-exact
histo -t 16 (15.3M)      2.00x          0.02s -> 0.01s              50.0 MiB ->   51.0 MiB (0 MiB VRAM) 100% byte-exact
query (500k stdin)       2.58x          0.67s -> 0.26s             180.0 MiB ->  180.0 MiB (0 MiB VRAM) 100% byte-exact
```

*Key v0.2.0 changes: zero-copy little-endian `DbReader` slice accessors, branchless & 32-way interleaved prefetching batch binary search for `query`, 4-base LUT `decode_kmer` + `std::fmt`-free buffered ASCII output for `dump`/`query`, zero-fill-free `extract_kmers` output buffer handling, unaligned-only `_mm512_storeu_si512`/`_mm256_storeu_si256` in C11 SIMD kernels, and reduced peak RSS (-17% to -25%) on `count`.*

## Determinism & Parity Verification

Verified 100.00% exact agreement (`diff=0`) against stock Jellyfish 2.3.0 across:
- `stats`, `histo` (default & `-l/-h/-i/-f`), sorted `dump -c`, `dump -L/-U`, `query` (positional, `-s`, `-i`, canonical & non-canonical), and `merge` (sum, `-m`, `-M`)
- `k=15`, `k=21`, and `k=31`; both `-C` canonical and non-canonical modes; FASTQ `-Q` quality filtering; `--if` filter mode; `.fa.gz`/`.fq.gz` and `/dev/stdin`
- 100% byte-identical `.jf` SHA-256 across CPU `-t 1`, `-t 16`, `--simd scalar`, `--simd avx2`, cgroup oversubscription (`taskset -c 0 -t 8`), `CUDA_VISIBLE_DEVICES="" --device auto`, and GPU NVIDIA L40 + NVIDIA RTX A5000 across both CUDA 13 and CUDA 12 libraries

## Drop-In Usage

```bash
# Identical to stock Jellyfish 2.3.0 (pure CPU SIMD by default, 0 MiB VRAM)
jellyfish count -m 21 -s 100M -t 16 -C -o mer_counts.jf reads.fq.gz
jellyfish stats mer_counts.jf
jellyfish histo -t 16 mer_counts.jf
jellyfish dump -c -L 2 -U 100 mer_counts.jf > kmers.tsv
jellyfish query mer_counts.jf ACGTACGTACGTACGTACGTA
jellyfish query -s contigs.fa mer_counts.jf
jellyfish merge -o merged.jf sample1.jf sample2.jf
jellyfish info -j mer_counts.jf

# Opt into GPU acceleration (CUDA 13 or CUDA 12 via dlopen)
jellyfish-fast count -m 21 -s 100M -t 16 -C --device gpu -o mer_counts.jf reads.fq
jellyfish-fast count -m 21 -s 100M -t 16 -C --device auto -o mer_counts.jf reads.fq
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

Override the CUDA library path at runtime with `JELLYFISH_FAST_CUDA_LIB=/path/to/libjellyfish_fast_cuda.so`.
