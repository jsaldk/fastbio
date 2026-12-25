# aragorn-fast

> **Original Tool:** [ARAGORN v1.2.36](http://www.ansikte.se/ARAGORN/) (GPL-2.0)
> **Original Authors:** Dean Laslett and Björn Canbäck
> **Papers:**
> - Laslett, D. and Canbäck, B. (2004). *ARAGORN, a program for the detection of transfer RNA and transfer-messenger RNA genes in nucleotide sequences.* **Nucleic Acids Research**, 32(1):11–16. https://doi.org/10.1093/nar/gkh152
> - Laslett, D. and Canbäck, B. (2008). *ARWEN: a program to detect tRNA genes in metazoan mitochondrial nucleotide sequences.* **Bioinformatics**, 24(2):172–175. https://doi.org/10.1093/bioinformatics/btm573
>
> This native Rust + C11 SIMD implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers when publishing results!

`aragorn-fast` is a zero-dependency, drop-in, multi-threaded Rust + C11 SIMD (`AVX-512` / `AVX2` / scalar runtime dispatch) replacement for **ARAGORN v1.2.36** for detecting tRNA, mtRNA, and tmRNA genes in nucleotide sequences (plain FASTA, `.gz`, GenBank, or stdin `-`).

It produces **100% byte-identical output** (`0` bytes `diff -u`) to upstream ARAGORN v1.2.36 across standard Prokka (`-l -gc11 -w`), default cloverleaf, tRNA-only (`-t`), tmRNA-only (`-m`), intron (`-i`/`-if`/`-io`/`-ir`), circular/linear (`-c`/`-l`), FASTA (`-fasta`/`-fo`/`-fon`/`-fos`/`-fons`), and metazoan/mammalian mitochondrial (`-mt`/`-mtmam`/`-mtx`/`-tv`) modes, with **100% deterministic output order** regardless of thread count (`--threads 1 == --threads 16`).

---

## Benchmarks (CPU, Before -> After)

Measured as median of 5 interleaved runs on a 32-core AMD EPYC 7452 (AVX2) comparing unmodified ARAGORN v1.2.36 (`1t`) against `aragorn-fast` (`1t` matched single-thread and `16t` multi-thread):

```
Dataset / Mode                        Mode    Speedup   Time Before -> After    RSS Before -> After   Parity
------------------------------------------------------------------------------------------------------------
E. coli 4.7 Mbp (-l -gc11 -w)         CPU 1t    6.2x    1.75s -> 0.28s          2.0 MB -> 11.0 MB     0 B diff
E. coli 4.7 Mbp (-l -gc11 -w)         CPU 16t  43.8x    1.75s -> 0.04s          2.0 MB -> 11.0 MB     0 B diff
E. coli 4.7 Mbp (default -q)          CPU 1t    6.2x    1.75s -> 0.28s          2.0 MB -> 11.0 MB     0 B diff
E. coli 4.7 Mbp (default -q)          CPU 16t  43.8x    1.75s -> 0.04s          2.0 MB -> 11.0 MB     0 B diff
E. coli 4.7 Mbp (-l -gc11 -t -w)      CPU 1t    3.3x    0.59s -> 0.18s          2.0 MB -> 11.0 MB     0 B diff
E. coli 4.7 Mbp (-l -gc11 -t -w)      CPU 16t  19.7x    0.59s -> 0.03s          2.0 MB -> 11.0 MB     0 B diff
Archaea 2.3 Mbp (-l -gc11 -t -i -w)   CPU 1t    5.3x    5.59s -> 1.06s          2.0 MB ->  7.0 MB     0 B diff
Archaea 2.3 Mbp (-l -gc11 -t -i -w)   CPU 16t  69.9x    5.59s -> 0.08s          2.0 MB ->  7.0 MB     0 B diff
Yeast 12.2 Mbp 16chr (-l -gc11 -w)    CPU 1t    5.6x    3.57s -> 0.64s          2.0 MB -> 25.0 MB     0 B diff
Yeast 12.2 Mbp 16chr (-l -gc11 -w)    CPU 16t  35.7x    3.57s -> 0.10s          2.0 MB -> 25.0 MB     0 B diff
Metagenome 63 Mbp 20c (-l -gc11 -w)   CPU 1t    5.9x   22.18s -> 3.76s          2.0 MB -> 73.0 MB     0 B diff
Metagenome 63 Mbp 20c (-l -gc11 -w)   CPU 16t  40.3x   22.18s -> 0.55s          2.0 MB -> 73.0 MB     0 B diff
Human mtDNA x200 3.3 Mbp (-mt -w)     CPU 1t    1.1x  177.14s -> 157.19s        2.0 MB -> 10.0 MB     0 B diff
Human mtDNA x200 3.3 Mbp (-mt -w)     CPU 16t  16.9x  177.14s -> 10.51s         2.0 MB -> 10.0 MB     0 B diff
```

- **GPU:** CPU-only algorithm (no GPU kernel needed).
- **Peak RSS:** Bounded streaming batches (~7–73 MB depending on contig size); zero external runtime libraries (`ldd` links only `libc` and `libgcc_s`).

---

## v0.2.0 Improvements (CPU, v0.1.0 -> v0.2.0)

Key optimizations in `v0.2.0` (exact 0-byte output difference vs `v0.1.0` and `1t == 16t` determinism):

1. **O(1) mitochondrial D-arm/T-arm bucket indexing & spacer bitmask (`csrc/mt_scanner.c`):** Replaces repeated linear scans over `thit`/`dhit` with ascending-index bucket lists (`t_head`/`d_head`) and a 64-bit `d_c_mask` pre-filter covering `spacer1 in {1,2,3}` and `spacer2 in {0,1,2}`.
2. **O(1) mitochondrial GC prefix sum (`csrc/mt_scanner.c`):** Replaces per-`ahit` byte loops with a single window-level `gc_pref` prefix sum.
3. **Single-pass FASTA sequence encoding (`src/fasta.rs`):** Detects `>` and `LOCUS` record delimiters inline via existing `BASE_MAP` sentinel codes instead of three passes per line.
4. **Unaligned-only ZMM loads (`csrc/kernels_avx512.c`):** Uses `_mm512_loadu_si512` everywhere (zero aligned `_mm512_load_*`/`_mm512_store_*` ops).

Measured on a 32-core AMD EPYC 7452 (AVX2) against `aragorn-fast v0.1.0` on synthetic bacterial, archaeal, yeast, metagenome, and mitochondrial genomes:

```
Dataset / Mode                        Mode     Speedup   v0.1.0 -> v0.2.0     RSS v0.1.0 -> v0.2.0   Parity
-------------------------------------------------------------------------------------------------------------
Bacterial 4.7 Mbp (-l -gc11 -w)       CPU 1t     1.04x     0.28s -> 0.27s     11.0 MB -> 11.0 MB     0 B diff
Bacterial 4.7 Mbp (-l -gc11 -w)       CPU 8t     1.20x     0.06s -> 0.05s     11.0 MB -> 11.0 MB     0 B diff
Bacterial 4.7 Mbp (-l -gc11 -w)       CPU 16t    1.33x     0.04s -> 0.03s     11.0 MB -> 11.0 MB     0 B diff
Bacterial 4.7 Mbp (-l -gc11 -t -w)    CPU 1t     1.06x     0.18s -> 0.17s     11.0 MB -> 11.0 MB     0 B diff
Archaea 2.3 Mbp (-l -gc11 -t -i -w)   CPU 16t    1.00x     0.09s -> 0.09s      6.0 MB ->  6.0 MB     0 B diff
Yeast 12.2 Mbp 16c (-l -gc11 -w)      CPU 1t     1.03x     0.63s -> 0.61s     26.0 MB -> 26.0 MB     0 B diff
Yeast 12.2 Mbp 16c (-l -gc11 -w)      CPU 16t    1.25x     0.10s -> 0.08s     26.0 MB -> 26.0 MB     0 B diff
Metagenome 20 Mbp 20c (-l -gc11 -w)   CPU 1t     1.03x     1.23s -> 1.20s     41.0 MB -> 41.0 MB     0 B diff
Metagenome 20 Mbp 20c (-l -gc11 -w)   CPU 8t     1.14x     0.24s -> 0.21s     41.0 MB -> 41.0 MB     0 B diff
Metagenome 20 Mbp 20c (-l -gc11 -w)   CPU 16t    1.21x     0.17s -> 0.14s     41.0 MB -> 41.0 MB     0 B diff
mtDNA 0.5 Mbp 30c (-mt -w)            CPU 1t     1.27x    25.19s -> 19.82s     3.0 MB ->  4.0 MB     0 B diff
mtDNA 0.5 Mbp 30c (-mt -w)            CPU 8t     1.28x     3.46s ->  2.71s     3.0 MB ->  3.0 MB     0 B diff
mtDNA 0.5 Mbp 30c (-mt -w)            CPU 16t    1.28x     1.79s ->  1.40s     3.0 MB ->  3.0 MB     0 B diff
mtDNA 0.5 Mbp 30c (-mtmam -w)         CPU 16t    1.25x     1.63s ->  1.30s     3.0 MB ->  3.0 MB     0 B diff
```

---

## Drop-In Usage

`aragorn-fast` (and the portable drop-in `wrappers/aragorn` script) accepts the exact ARAGORN v1.2.36 command-line syntax, plus optional `--threads N` (or `ARAGORN_THREADS=N`), `.gz` inputs, and `-` for stdin:

```bash
# Prokka / Bakta bacterial annotation mode
aragorn-fast -l -gc11 -w genome.fna

# Explicit thread count (default: auto up to min(available_cores, 16))
aragorn-fast -l -gc11 -w --threads 8 metagenome.fna.gz

# Default full cloverleaf + frequency table output
aragorn-fast genome.fna

# Archaeal tRNA search with C-loop introns
aragorn-fast -l -gc11 -t -i -w archaea.fna

# Metazoan / Mammalian mitochondrial tRNA search (ARWEN)
aragorn-fast -mt -w mito.fna
aragorn-fast -mtmam -w mito.fna

# Reading from stdin
zcat genome.fna.gz | aragorn-fast -l -gc11 -w -
```

---

## Architecture Highlights

1. **Packed 1-byte Base Representation & Runtime-Dispatched C11 SIMD (`csrc/`):**
   - Separate `scalar`, `AVX2` (`-mavx2`), and `AVX-512` (`-mavx512f -mavx512bw`) translation units selected via runtime `CPUID` + `XGETBV` (no `-march=native` `SIGILL` on AVX2-only hosts; supports `ARAGORN_SIMD=scalar|avx2|avx512` override).
   - Vectorized `vpshufb` LUT kernels for reverse-complement, 4-base B-box/T-loop motif scanning (`af_find_tstems`), 7-base acceptor-stem matching (`af_find_astem5`), 5-base anticodon-stem matching (`af_find_cstem5_scored`), 8-base tmRNA resume scanning (`af_find_resume_candidates`), and 8x5 tmRNA C-stem evaluation (`af_eval_tmrna_cstem`).
2. **Mathematically Exact Early-Pruning Bounds:**
   - Tight upper bounds on T-arm/acceptor/C-stem/resume energies eliminate >90% of impossible tmRNA and intron evaluations with zero approximation and 0-byte output difference.
3. **Deterministic, Deadlock-Free Multi-Threading (`src/parallel.rs`):**
   - Flattens `(contig_idx, window_idx)` across bounded streaming batches using `std::thread::scope` and `AtomicUsize` work stealing, parallelizing both single large chromosomes and multi-contig metagenomes, then replays `find_slot` overlap resolution in exact sequential order.
   - Zero blocking channels; reader/parser/gzip/writer errors propagate immediately and exit non-zero cleanly under multi-thread mode.

---

## Requirements & Build

- **Runtime:** Linux x86_64 or ARM64 (`libc` + `libgcc_s` only; pure-Rust `flate2`/`zlib-rs` handles `.gz` without `libz.so`).
- **Build:** Rust toolchain (`cargo` >= 1.75) and a C11 compiler (`gcc` or `clang`).

```bash
cargo build --release
cargo test --release
```

## License

GNU General Public License v2.0 (`GPL-2.0-only`). See [LICENSE](LICENSE).
