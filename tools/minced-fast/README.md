# minced-fast

> **Original Tool & Scientific Credit**
> - **Original Tool:** [MinCED 0.4.2](https://github.com/ctSkennerton/minced) (*Mining CRISPRs in Environmental Datasets*)
> - **Original Authors:** Florent Angly (2011), Connor Skennerton (2013–2019), based on CRT by Charles Bland et al.
> - **Paper:** Charles Bland, Teresa L. Ramsey, Fareed Sabree, Micheal Lowe, Kyndall Brown, Nikos C. Kyrpides, and Philip Hugenholtz, *"CRISPR Recognition Tool (CRT): a tool for automatic detection of clustered regularly interspaced palindromic repeats"*, **BMC Bioinformatics** 2007, **8**:209 ([doi:10.1186/1471-2105-8-209](https://doi.org/10.1186/1471-2105-8-209)).
> - **Upstream License:** GNU General Public License v3.0 (MinCED). This clean-room native rewrite is licensed under the MIT License.
> - *This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite Bland et al. (2007) and MinCED!*

`minced-fast` is a clean-room, zero-dependency pure-Rust (`std`-only) + C11 AVX-512/AVX2/scalar SIMD + optional runtime-loaded (`dlopen`) dual CUDA 13 / CUDA 12 drop-in acceleration of **MinCED 0.4.2** for detecting CRISPR arrays in microbial genomes and metagenomes.

## Highlights

- **100% Drop-In MinCED 0.4.2 Compatibility:** Preserves all upstream CLI flags (`-searchWL`, `-minNR`, `-minRL`, `-maxRL`, `-minSL`, `-maxSL`, `-gff`, `-gffFull`, `-spacers`, `-h`/`--help`, `--version`, positional `<input.fa> [output.txt] [output.gff]`) and produces byte-exact `.txt`, `.gff`, `-gffFull`, and `_spacers.fa` output, plus transparent `.fa.gz` and stdin (`-`) input support.
- **Pure CPU by Default (`0 MiB` VRAM):** Runs on CPU (`--device cpu`) by default with zero CUDA/NVIDIA library loads (`LD_DEBUG=libs` clean). Runtime CPUID automatically selects AVX-512BW, AVX2, or scalar C11 kernels.
- **Opt-In Dual CUDA 13 / CUDA 12 Acceleration:** Pass `--device gpu`, `--gpu 1`, or `--device auto` to offload exact k-mer repeat-pair seed scanning across large metagenomes via runtime `dlopen` of `libminced_fast_cuda.so` (CUDA 13: `sm_75,80,86,89,90,120` + `compute_120` PTX) or `libminced_fast_cuda_cu12.so` (CUDA 12: `sm_75,80,86,89,90` + `compute_90` PTX), with 100% byte-for-byte identical output to CPU.
- **Minimal Footprint & Pure Dynamic Linking:** Binary links only `libc.so.6` and `libgcc_s.so.1`; CUDA backend `.so` libraries link only `libc.so.6` (`cudart`, `libstdc++`, and `libgcc` statically linked).

## Benchmarks (Before -> After vs Stock Java MinCED 0.4.2)

Measured head-to-head against unmodified Java MinCED 0.4.2 on:
- **Single genome:** *Methanobrevibacter ruminantium* M1 (`mrum-genome.fa`, 2.94 Mbp, 4 real CRISPR arrays, 123 repeats).
- **Large metagenome:** 100-contig multi-genome cohort (`111.28 Mbp`, 48 CRISPR arrays across real archaeal/bacterial/fungal genomes + planted arrays).

```text
Dataset               Mode                                  Speedup   Time (Before -> After)    RAM / VRAM (Before -> After)            Parity
--------------------  ------------------------------------  --------  ------------------------  --------------------------------------  ----------------
Single genome 2.9Mbp  CPU 1t  (default --device cpu, AVX2)  19.9x     0.618s -> 0.031s          183.5 MiB ->   4.0 MiB (0 MiB VRAM)     100% byte-exact
Single genome 2.9Mbp  CPU 16t (default --device cpu, AVX2)  22.1x     0.618s -> 0.028s          183.5 MiB ->   4.0 MiB (0 MiB VRAM)     100% byte-exact
Single genome 2.9Mbp  GPU opt-in (RTX A5000, CU13 / CU12)    1.6x     0.618s -> 0.377s/0.383s   183.5 MiB -> 188.4 MiB (<=318 MiB VRAM) 100% byte-exact
Single genome 2.9Mbp  GPU opt-in (NVIDIA L40, CU13 / CU12)   1.4x     0.618s -> 0.442s/0.475s   183.5 MiB -> 164.6 MiB (<=540 MiB VRAM) 100% byte-exact
Metagenome 111.3Mbp   CPU 1t  (default --device cpu, AVX2)  13.3x     7.016s -> 0.528s         1413.1 MiB -> 108.0 MiB (0 MiB VRAM)     100% byte-exact
Metagenome 111.3Mbp   CPU 16t (default --device cpu, AVX2)  38.5x     7.016s -> 0.182s         1413.1 MiB -> 108.0 MiB (0 MiB VRAM)     100% byte-exact
Metagenome 111.3Mbp   GPU opt-in (RTX A5000, CU13 / CU12)   10.8x     7.016s -> 0.660s/0.652s  1413.1 MiB -> 297.2 MiB (318 MiB VRAM)   100% byte-exact
Metagenome 111.3Mbp   GPU opt-in (NVIDIA L40, CU13 / CU12)   9.7x     7.016s -> 0.720s/0.745s  1413.1 MiB -> 275.3 MiB (540 MiB VRAM)   100% byte-exact
```

*CPU benchmarks run on AMD EPYC 7452 (`--device cpu`, default). GPU wall times include one-shot CUDA driver context initialization (~350 ms). For typical single-genome and metagenome runs, default multi-threaded CPU SIMD mode is fastest and uses 0 MiB VRAM.*

## v0.2.0 Optimizations (Before -> After vs v0.1.0)

`v0.2.0` upgrades the direct-sequence AVX2 and AVX-512BW k-mer scanners to full exact `k`-byte SIMD comparisons with balanced reduction trees (unaligned loads only, zero survivor branch loops, zero scalar `kmer_eq` calls on false positives), fuses FASTA in-place compaction with uppercase normalization in a single L1-hot pass, hoists per-thread SIMD chunk scratch buffers across contigs, and specializes `k == 8` exact comparisons in Phase 2 using unaligned `u64` loads.

Measured head-to-head (interleaved 5-run min / median, synthetic bacterial genomes with planted CRISPR arrays; 4 arrays in 3.0 Mbp single genome, 50 arrays across 100 contigs in 111.4 Mbp metagenome):

```text
Dataset               Mode                        Speedup (min / med)  Time min (v0.1.0 -> v0.2.0)  Time med (v0.1.0 -> v0.2.0)  RSS (v0.1.0 -> v0.2.0)       Parity
--------------------  --------------------------  -------------------  ---------------------------  ---------------------------  ---------------------------  ----------------
Single genome 3.0Mbp  CPU 1t  (default, AVX2)     1.30x / 1.29x        0.0131s -> 0.0101s           0.0143s -> 0.0111s             4.0 MiB ->   4.0 MiB       100% byte-exact
Single genome 3.0Mbp  CPU 8t  (default, AVX2)     1.09x / 1.12x        0.0100s -> 0.0092s           0.0108s -> 0.0096s             4.0 MiB ->   4.0 MiB       100% byte-exact
Single genome 3.0Mbp  CPU 16t (default, AVX2)     1.17x / 1.21x        0.0114s -> 0.0098s           0.0120s -> 0.0099s             4.0 MiB ->   4.0 MiB       100% byte-exact
Metagenome 111.4Mbp   CPU 1t  (default, AVX2)     1.43x / 1.53x        0.3708s -> 0.2597s           0.4082s -> 0.2668s           107.0 MiB -> 107.0 MiB       100% byte-exact
Metagenome 111.4Mbp   CPU 8t  (default, AVX2)     1.22x / 1.21x        0.1918s -> 0.1573s           0.1990s -> 0.1643s           107.0 MiB -> 107.0 MiB       100% byte-exact
Metagenome 111.4Mbp   CPU 16t (default, AVX2)     1.16x / 1.17x        0.1751s -> 0.1509s           0.1788s -> 0.1527s           107.0 MiB -> 107.0 MiB       100% byte-exact
```

## Determinism & Parity Verification

Verified 100% byte-for-byte identical `.txt` (excluding the timing footer line), `.gff`, `-gffFull`, and `_spacers.fa` outputs across:
- 7 real microbial genomes (27.4 Mbp total) + 111.28 Mbp metagenome cohort (100 contigs, 48 CRISPR arrays)
- Plain `.fa`, gzipped `.fa.gz`, and stdin (`-`)
- CPU 1t, CPU 16t, `--simd scalar`, `--simd avx2`, cgroup oversubscription (`taskset -c 0 -t 8`), `CUDA_VISIBLE_DEVICES="" --device auto`
- Dual CUDA 13 & CUDA 12 libraries across NVIDIA L40 and NVIDIA RTX A5000

## Drop-In Usage

```bash
# Identical to stock MinCED 0.4.2 (uses pure CPU SIMD by default, 0 MiB VRAM)
minced genome.fa
minced metagenome.fa.gz crisprs.txt crisprs.gff
minced -gff -spacers metagenome.fa crisprs.gff
minced -gffFull -minNR 4 -minRL 24 -maxRL 47 metagenome.fa crisprs_full.gff

# Control thread count or opt into GPU acceleration
minced-fast -t 16 metagenome.fa crisprs.txt crisprs.gff
minced-fast --device gpu -t 8 metagenome.fa crisprs.txt crisprs.gff
minced-fast --device auto -t 16 metagenome.fa crisprs.txt crisprs.gff
```

## Build from Source

Requires only Rust (`rustc` / `cargo`, zero external crates) and a C11 compiler (`gcc` or `clang`):

```bash
cargo test
cargo build --release
```

To also build the optional dual CUDA 13 and CUDA 12 runtime-loaded shared libraries:

```bash
./scripts/build_cuda.sh ./dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

Override the CUDA library path at runtime with `MINCED_FAST_CUDA_LIB=/path/to/libminced_fast_cuda.so`.
