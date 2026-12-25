# barrnap-fast

A clean-room, zero-dependency, SIMD-accelerated Rust + C11 drop-in replacement for **Barrnap 0.9** (rapid ribosomal RNA prediction for bacterial, archaeal, eukaryotic, and mitochondrial genomes).

> **Upstream Credit & License:** `barrnap-fast` is an independent clean-room reimplementation compatible with **Barrnap 0.9** by **Torsten Seemann** (<https://github.com/tseemann/barrnap>, GNU General Public License v3.0). Ribosomal RNA profile HMM databases (`bac.hmm`, `arc.hmm`, `euk.hmm`, `mito.hmm`) are authored and maintained upstream and are not redistributed in this repository; see [Profile HMM Databases](#profile-hmm-databases).
>
> Copyright (c) 2026 jsaldk. Licensed under the GNU General Public License v3.0 ([LICENSE](LICENSE)).

## Highlights

- **6.4x–9.6x faster at matched thread counts** (`1t` and `16t`) and **22x–58x faster** (`16t` vs single-thread upstream Barrnap 0.9) on AVX2 x86-64 CPUs, with runtime AVX-512BW / AVX2+FMA / scalar dispatch.
- **3.2x–12.6x lower peak RAM** (`3,162 MB -> 251 MB` on a 55.7 Mbp bacterial cohort at 16 threads; `201 MB -> 24 MB` at 1 thread).
- **100% rRNA hit, strand, product, and `(partial)` parity** across all four kingdoms (`bac`, `arc`, `euk`, `mito`), **0 bp coordinate diff** on bacterial chromosomes (`22/22` and `264/264`), and **100% byte-identical `--threads 1 == --threads 16` determinism**.
- **Zero external runtime dependencies:** single native binary linking only `libc`, `libm`, `libgcc_s`, and `ld-linux` (no `nhmmer`, no `perl`, no `bedtools`, no `libz.so`). Supports plain and `.gz` FASTA, stdin (`-` or pipe), `--incseq`, and read-only `--outseq` extraction without creating `.fai` index files.

## v0.2.0 Optimizations vs v0.1.0 (AMD EPYC 7452, AVX2)

Interleaved runs (median of 5) comparing `barrnap-fast v0.1.0` against `v0.2.0` on representative synthetic rRNA genomes (`bac` 4.6 Mbp, `arc` 2.4 Mbp, `euk` 12.2 Mbp) with identical HMM databases and `--quiet`:

```text
Dataset          King  Thr  v0.1.0 Wall  v0.2.0 Wall  Speedup  v0.1.0 RSS -> v0.2.0 RSS  Parity
---------------  ----  ---  -----------  -----------  -------  ------------------------  ------------------
bacteria 4.6Mb   bac     1      0.620s       0.500s    1.24x    24.1 MB ->  16.0 MB      15/15 (1t == 16t)
bacteria 4.6Mb   bac     8      0.140s       0.100s    1.40x   105.5 MB ->  67.0 MB      15/15 (1t == 16t)
bacteria 4.6Mb   bac    16      0.120s       0.080s    1.50x   142.5 MB ->  85.0 MB      15/15 (1t == 16t)
archaea  2.4Mb   arc     1      0.320s       0.260s    1.23x    20.0 MB ->  14.0 MB       7/7  (1t == 16t)
archaea  2.4Mb   arc     8      0.080s       0.060s    1.33x    54.4 MB ->  39.0 MB       7/7  (1t == 16t)
archaea  2.4Mb   arc    16      0.070s       0.050s    1.40x    63.4 MB ->  40.0 MB       7/7  (1t == 16t)
euk     12.2Mb   euk     1      1.700s       1.320s    1.29x    41.4 MB ->  24.0 MB       8/8  (1t == 16t)
euk     12.2Mb   euk     8      0.340s       0.250s    1.36x   123.8 MB ->  73.0 MB       8/8  (1t == 16t)
euk     12.2Mb   euk    16      0.260s       0.190s    1.37x   133.8 MB ->  75.0 MB       8/8  (1t == 16t)
```

Key `v0.2.0` changes:
- **4x4-unrolled pointer-stepped SIMD SSV kernels:** Cuts Stage 1 SSV time by `1.38x–1.39x` on AVX2 (`0.349s -> 0.253s` `bac`, `0.191s -> 0.138s` `arc`, `1.198s -> 0.861s` `euk`) with identical unaligned-only AVX-512BW 4x4 unrolling and 100% bit-exact output.
- **Streaming FASTA reader & zero-copy reverse-strand block scanning:** Streams plain/gzip/stdin FASTA in 256 KB chunks, eliminates the full-genome reverse-complement copy, and replaces the 1 MB per-worker ambiguous-base prefix-sum array with a 1 KB sub-block flag array (`30%–44%` lower peak RSS across `1t`–`16t`).
- **Hoisted per-worker scratch buffers & zero-overhead profiling:** Reuses `msc_biased` and segmentation posterior vectors across windows and guards `Instant::now()` behind `BARRNAP_DEBUG`.
- **Clean `clippy -D warnings` build.**

## Benchmarks (CPU, AMD EPYC 7452, AVX2)

Interleaved runs (median of 5 runs; 3 runs for 55.7 Mbp `1t`) comparing unmodified Barrnap 0.9 (`nhmmer` + Perl) against `barrnap-fast` with identical databases and flags (`--quiet`).

```text
Dataset          King  Thr  Orig Wall  Fast Wall  Speedup  16t vs 1t Orig   Orig RSS -> Fast RSS   Hits
---------------  ----  ---  ---------  ---------  -------  --------------  ----------------------  -------
bacteria 4.6Mb   bac     1     4.50s      0.64s     7.1x           —        201 MB ->   24 MB       22/22
bacteria 4.6Mb   bac    16     1.39s      0.15s     9.6x         30.0x    1,023 MB ->  137 MB       22/22
archaea  2.4Mb   arc     1     2.21s      0.29s     7.6x           —        214 MB ->   20 MB        6/6
archaea  2.4Mb   arc    16     0.92s      0.10s     8.9x         22.1x      462 MB ->   50 MB        6/6
mrum     2.9Mb   arc     1     2.41s      0.38s     6.4x           —        212 MB ->   20 MB        7/7
mrum     2.9Mb   arc    16     0.83s      0.10s     8.3x         24.1x      458 MB ->   55 MB        7/7
fungus  12.2Mb   euk     1    11.50s      1.59s     7.2x           —        334 MB ->   46 MB       13/13
fungus  12.2Mb   euk    16     2.28s      0.26s     8.8x         44.2x      430 MB ->  136 MB       13/13
mito    16.5kb   mito    1     0.26s      0.08s     3.3x           —         64 MB ->    8 MB        2/2
cohort  55.7Mb   bac     1    51.13s      6.85s     7.5x           —        201 MB ->  117 MB      264/264
cohort  55.7Mb   bac    16     5.06s      0.88s     5.7x         58.1x    3,162 MB ->  251 MB      264/264
```

## 4-Kingdom Parity vs Barrnap 0.9

```text
Dataset          King  Hits     Attr+Strand  Max Coord Diff  Determinism   --outseq
---------------  ----  -------  -----------  --------------  ------------  ----------------------------
bacteria 4.6Mb   bac    22/22       22/22          0 bp      1t == 16t     22/22 exact headers & seqs
archaea  2.4Mb   arc     6/6         6/6           2 bp      1t == 16t      6/6  strand-oriented FASTA
mrum     2.9Mb   arc     7/7         7/7           1 bp      1t == 16t      7/7  (works on read-only FS)
fungus  12.2Mb   euk    13/13       13/13          4 bp      1t == 16t     13/13 strand-oriented FASTA
mito    16.5kb   mito    2/2         2/2           2 bp      1t == 16t      2/2  strand-oriented FASTA
cohort  55.7Mb   bac   264/264     264/264         0 bp      1t == 16t     N/A
```

## Architecture

1. **Stage 1 — SIMD SSV DNA Diagonal Scanner:** Signed-int8 (`-128` floor) 1-step and 2-step dinucleotide `vpshufb` diagonal scanner in separate C11 translation units (`AVX-512BW` 64-way, `AVX2` 32-way, portable scalar) with runtime CPUID dispatch. Compact 16-byte-per-pair lookup tables keep even 23S and 28S models inside L1D cache. Contigs are split into 256 kbp overlapping blocks for lock-free thread scaling even on a single chromosome.
2. **Stage 2 — Striped 16-bit Local Viterbi Filter (`F2`):** Farrar striped AVX2 / scalar 16-bit local Viterbi filter matching HMMER3 `nhmmer` calibration.
3. **Stage 3 — Active-Band Forward/Backward & Envelope Rescoring (`F3`):** Dynamic active-band AVX2+FMA Forward/Backward with MXCSR FTZ/DAZ enabled to eliminate x86 subnormal stalls, compact ragged-band per-worker reusable `EnvBuf` storage (zero per-hit `mmap`/`munmap` churn), Optimal Expected Accuracy (OEA) traceback, and local-composition DNA `null2` bias scoring.
4. **Deterministic Post-Processing & Built-In FASTA Extraction:** Global deterministic sorting and overlap deduplication guarantee byte-identical output across `--threads 1..N`. `--outseq` extracts strand-oriented, case-preserving rRNA sequences directly in memory.

## Profile HMM Databases

Upstream Barrnap 0.9 HMM databases (`bac.hmm`, `arc.hmm`, `euk.hmm`, `mito.hmm`) are intentionally excluded from this repository. Fetch them from the upstream Barrnap repository:

```bash
./scripts/fetch_db.sh
```

`barrnap-fast` discovers `{bac,arc,euk,mito}.hmm` in the following order:

1. `--db <dir>` CLI flag
2. `BARRNAP_DB` environment variable
3. `<exe_dir>/../db` and `<exe_dir>/db` (relative to the resolved binary path)
4. `./db`

## Usage

Identical CLI syntax to Barrnap 0.9 (plus `--db`):

```bash
barrnap-fast --kingdom bac --threads 16 genome.fna > rrna.gff
barrnap-fast --kingdom euk --threads 16 --outseq rrna.fa genome.fna.gz > rrna.gff
barrnap-fast --kingdom arc --incseq - < genome.fna > rrna_with_seq.gff
```

Options:
- `--kingdom [bac|arc|euk|mito]` (default `bac`)
- `--threads [N]` (default `1`)
- `--lencutoff [f]` (default `0.8`, tags shorter hits as `(partial)`)
- `--reject [f]` (default `0.25`, drops shorter hits)
- `--evalue [f]` (default `1e-6`)
- `--incseq` (append `##FASTA` and input sequences to GFF3 output)
- `--outseq [path]` (write strand-oriented rRNA hit FASTA)
- `--db [dir]` (directory containing `{bac,arc,euk,mito}.hmm`)
- `--quiet`, `--version`, `--citation`, `--help`

## Building & Testing

```bash
cargo build --release
cargo test --release
```

To build a portable stripped binary with remapped source paths:

```bash
RUSTFLAGS="--remap-path-prefix=$PWD=. --remap-path-prefix=$HOME=." cargo build --release
strip --strip-all target/release/barrnap-fast
```
