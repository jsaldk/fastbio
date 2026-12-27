# mmseqs-fast

| | |
|---|---|
| **Original Tool** | [MMseqs2](https://github.com/soedinglab/MMseqs2) release 18-8cc5c (`easy-search`, `easy-linsearch`, `easy-cluster`, `easy-linclust`, `createdb`, `search`, `linsearch`, `convertalis`) |
| **Original Authors** | Martin Steinegger, Johannes Söding and the MMseqs2 Development Team (Söding lab, MPI for Multidisciplinary Sciences; Steinegger lab, Seoul National University) |
| **Papers** | Steinegger M, Söding J (2017). *MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets.* Nat Biotechnol 35: 1026–1028. [doi:10.1038/nbt.3988](https://doi.org/10.1038/nbt.3988) · Steinegger M, Söding J (2018). *Clustering huge protein sequence sets in linear time.* Nat Commun 9: 2542. [doi:10.1038/s41467-018-04964-5](https://doi.org/10.1038/s41467-018-04964-5) |
| **Upstream License** | MIT (MMseqs2 Development Team) |

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their papers!

`mmseqs-fast` is a clean-room Rust + C SIMD (AVX-512/AVX2) + CUDA reimplementation of the
MMseqs2 protein search and clustering workflows. It accepts MMseqs2 command lines (same module
names, positional arguments and option syntax) and reproduces upstream results: same hits,
scores, E-values and alignment columns for `easy-search` / `search`, linear-time k-mer search
for `easy-linsearch` / `linsearch`, and matching cluster assignments for `easy-cluster` /
`easy-linclust`. Everything runs in memory; `tmpDir` is accepted and created but not used. The
binary links only `libc`, `libm` and `libgcc_s`; CUDA support is a small shim loaded at run
time with `dlopen` (CUDA 13 build, with a CUDA 12 build as fallback).

## Usage

```bash
mmseqs-fast easy-linsearch query.fasta target.fasta result.m8 tmp --threads 16
mmseqs-fast easy-search    query.fasta target.fasta result.m8 tmp --threads 16
mmseqs-fast easy-cluster   seqs.fasta clu tmp --min-seq-id 0.5 -c 0.8 --threads 16
mmseqs-fast easy-linclust  seqs.fasta lin tmp --threads 16
# GPU: easy-linclust, easy-cluster, easy-search, easy-linsearch
mmseqs-fast easy-linclust  seqs.fasta lin tmp --threads 16 --device auto
mmseqs-fast easy-cluster   seqs.fasta clu tmp --min-seq-id 0.5 -c 0.8 --threads 16 --device gpu
mmseqs-fast easy-search    query.fasta target.fasta result.m8 tmp --prefilter-mode 1 --device gpu
```

`wrappers/mmseqs` is a drop-in `mmseqs` command (`mmseqs easy-linclust ...`) that runs
`mmseqs-fast` with the same arguments. With `--device auto` (the default), GPU acceleration
engages automatically for Smith-Waterman alignment when `>= 80,000` non-self pairs remain
(avoiding CUDA context initialization overhead on small or sparse runs) and for
`easy-search --prefilter-mode 1`, whenever a usable CUDA GPU is found; otherwise the identical
CPU SIMD path runs. As upstream does, `easy-search` and `easy-linsearch` turn on backtraces
(`-a`) automatically when `--format-output` asks for `cigar`, `qaln`, `taln` or `ppos`.

Linear search (`easy-linsearch` and `linsearch`) keeps all prefilter candidates
by default. Use `--max-seqs 300` to restore the previous limit per query.
Removing the limit can increase memory and alignment time on repetitive inputs.
The default for ordinary `search` and `easy-search` remains 300.

With FASTA input, `easy-linsearch` uses spaced seeds and masks low-complexity
regions on targets before seed selection. DB-mode `linsearch` defaults to
contiguous seeds and no masking. Explicit `--mask 0` disables masking on
both sides and `--mask 1` masks both. Alignment always uses the original
sequences. Use `--spaced-kmer-mode 0 --mask 0 --max-seqs 300` for the
previous candidate settings. The v0.3.0 tables below predate these changes.

### Unsupported options

These options are rejected up front: `mmseqs-fast` prints `Error: ...` on stderr and exits
with code 1, without running a different computation and without writing output.

| Option / value | Modules |
|---|---|
| `--gap-open` other than 11, `--gap-extend` other than 1 | all |
| `--score-bias` other than 0 | all |
| `--alignment-mode 4` (ungapped alignment) | all |
| `--sub-mat` other than `blosum62.out`, `--seed-sub-mat` other than `VTML80.out` (or `blosum62.out` for `linsearch`), `--alph-size` other than 21 | all |
| `-k` other than 0 (auto), 5, 6, 7 with the k-mer prefilter | easy-search / search (`--prefilter-mode 0`), easy-cluster |
| `--prefilter-mode` 3 or higher | easy-search / search |
| `--prefilter-mode` 1 or 2 | easy-cluster |
| `--cluster-reassign 1`, `--single-step-clustering`, `--cluster-steps 0` | easy-cluster |
| `--mask 1` | easy-linclust |
| `--mask-lower-case 1`, spaced seeds with `-k` 1–3 | easy-linsearch / linsearch |
| `--pick-n-sim-kmer` other than 1, `--result-direction` other than 0 or 1, `--mask-n-repeat` other than 0 | easy-linsearch / linsearch |
| `--format-mode` other than 0 or 4; `--format-output` columns `qset`, `qsetid`, `tset`, `tsetid`, `taxid`, `taxname`, `taxlineage` | easy-search, easy-linsearch, convertalis |
| unknown option names | all |

Options that only control upstream's on-disk databases or MPI (`--split*`, `--db-load-mode`,
`--compressed`, `--remove-tmp-files`, `--createdb-mode`, `--adjust-kmer-len`,
`--ignore-multi-kmer`, `--check-compatible`, `--search-type`, ...) are accepted and have no
effect.

## Speed (Before → After vs MMseqs2 18-8cc5c)

Matched head-to-head wall time (median of 3 runs), peak RSS, and per-process peak GPU VRAM on
identical hardware (`AMD EPYC 7642`, AVX2 + `NVIDIA L40`, 16 host threads) against stock
MMseqs2 `18-8cc5c`. Inputs: `ur50_1k` (1,000 UniRef50 queries), `ur50_10k` (10,000 UniRef50
queries), `sprot_100k` (100,000 Swiss-Prot seqs), `ur50_344k` (343,902 UniRef50 seqs), and
`sprot` (575,748 Swiss-Prot seqs, 209 M residues).

### CPU (AMD EPYC 7642, AVX2, 16 threads, median of 3)

```text
Workload                                MMseqs2    mmseqs-fast (CPU)   Speedup   Peak RSS (MMseqs2 -> fast)
easy-linclust   ur50_344k                7.98 s      0.85 s             9.4x     386 MB -> 446 MB
easy-linclust   sprot_100k               3.18 s      0.68 s             4.7x     128 MB -> 159 MB
easy-linclust   sprot (575k)            16.27 s      3.76 s             4.3x     684 MB -> 860 MB
easy-cluster    sprot_100k (id0.5 c0.8) 29.89 s      9.95 s             3.0x     977 MB -> 905 MB
easy-cluster    sprot_100k (default)    24.43 s      8.70 s             2.8x     995 MB -> 831 MB
easy-search     1k x sprot_100k (m0)     4.04 s      1.67 s             2.4x    1163 MB -> 962 MB
easy-search     1k x sprot (575k) (m0)  11.40 s      5.26 s             2.2x    2475 MB -> 4012 MB
easy-search     1k x sprot_100k (m1)    69.30 s     25.87 s             2.7x      87 MB -> 158 MB
easy-linsearch  10k x sprot_100k         0.74 s      0.32 s             2.3x      96 MB -> 157 MB
easy-linsearch  10k x sprot (575k)       2.55 s      1.44 s             1.8x     580 MB -> 866 MB
```

### GPU (NVIDIA L40 + AMD EPYC 7642, 16 host threads, CUDA 13 & CUDA 12, median of 3)

```text
Workload                                MMseqs2 (CPU)   CPU mode   GPU CU13    GPU CU12    Speedup (CU13 / CU12)   Peak VRAM
easy-search     1k x sprot_100k (m1)    69.30 s         25.87 s     3.31 s      3.33 s     20.9x / 20.8x           4640 MiB
easy-linclust   sprot (575k)            16.27 s          3.76 s     2.75 s      2.53 s      5.9x /  6.4x            544 MiB
easy-cluster    sprot_100k (id0.5 c0.8) 29.89 s          9.95 s     7.91 s      7.76 s      3.8x /  3.9x            448 MiB
easy-cluster    sprot_100k (default)    24.43 s          8.70 s     7.83 s      7.87 s      3.1x /  3.1x              -
easy-search     1k x sprot_100k (m0)     4.04 s          1.67 s     1.96 s      1.91 s      2.1x /  2.1x              -
easy-search     1k x sprot (575k) (m0)  11.40 s          5.26 s     5.41 s      5.50 s      2.1x /  2.1x              -
easy-linsearch  10k x sprot (575k)       2.55 s          1.44 s     1.44 s      1.44 s      1.8x /  1.8x            460 MiB
```

On Intel Xeon AVX-512 hardware (16t), the AVX-512 kernels (`sw_avx512.c`, `banded_avx512.c`,
`kmer_avx512.c`, `rescore_avx512.c`) deliver **2.9–3.0x** on `easy-search` mode 0, **3.5x** on
`easy-cluster`, **2.7–3.9x** on `easy-linsearch`, and **5.6–9.8x** on `easy-linclust`. For
short runs (`easy-linsearch` and `easy-search` mode 0 with few alignment pairs), `--device auto`
stays on CPU SIMD to avoid ~0.3 s CUDA context startup overhead; `--device gpu` forces GPU
alignment and produces byte-identical output.

### Key Acceleration Techniques (v0.3.0)

- **Compact `ExtMatrix` CSR storage** (`prefilter/kmer.rs`): stores only non-negative VTML80 3-mer scores with a bit-exact on-demand fallback for negative cutoffs, cutting prefilter peak RSS by **~210 MB (-31% to -34%)** on `easy-search` mode 0 and `easy-cluster`
- **L3-resident 1-bit k-mer occupancy bitset** (`prefilter/index.rs`, `prefilter/matcher.rs`): skips 86–96% of empty 6-mer `offsets` probes before DRAM lookup, delivering **1.93x** faster `easy-cluster` step-2 prefilter search (**1.49x** end-to-end) and **1.35x** faster `easy-search` mode-0 prefilter search
- **SIMD FASTA + parallel permutation** (`fasta_avx2/avx512.c`, `seqdb.rs`)
- **Single-pass 256-MSD L2-resident k-mer index** (`prefilter/index.rs`, zero atomics, zero sort pass)
- **Prefetched double-hit k-mer matcher + 8-way AVX2 diagonal scorer** (`prefilter/matcher.rs`, `diag_avx2.c`)
- **Exact AVX2+FMA tantan repeat masking** (`tantan_avx2.c`) with masked-database reuse across cascaded clustering steps
- **Exact AVX-512 / AVX2 row-SIMD banded Gotoh Smith-Waterman** (`banded_avx512.c`, `banded_avx2.c`), 6.5–7x faster than scalar banded SW
- **Unaligned AVX-512 ungapped loads/stores** (`ungapped_avx512.c`): zero aligned ZMM user-buffer ops
- **Overlapped CPU + CUDA 13/12 striped Smith-Waterman** (`sw_avx512/avx2.c`, `cuda/linclust.cu`) with descending-length pair scheduling and IEEE-754 FMA composition bias
- **Linear-time k-mer search** (`linsearch.rs`): L2-resident 1-bit Bloom filter + L3-resident hash table over the smaller database, streaming the larger database in parallel with SIMD rescoring and SW alignment
- **Zero compiler/clippy warnings** across all targets (`cargo clippy --all-targets`)

## Parity (vs MMseqs2 18-8cc5c, same inputs and parameters)

- `easy-search` (`ur50_1k x sprot_100k`, `ur50_1k x sprot`, `ur50_1k x sprot_100k --prefilter-mode 1`):
  **100.0%** of result lines identical (10,868 / 10,868; 25,904 / 25,904; 14,091 / 14,091).
  Only the order of query blocks differs.
- `easy-linclust` (`sprot_100k`, `ur50_344k`, `sprot`): **100.0%** of members have the exact
  same representative (`ARI = 1.0`), identical cluster counts (63,361; 343,866; 348,555), and
  identical representative sets.
- `easy-cluster`:
  - `sprot_100k` (default): **100.0%** same representative (`ARI = 1.0`, 13,973 == 13,973 clusters).
  - `sprot_100k` (`--min-seq-id 0.5 -c 0.8`): **99.992%** same representative (`ARI = 0.99997`,
    25,531 == 25,531 clusters).
- `easy-linsearch` / `linsearch`:
  - `ur50_10k x sprot_100k`: **100.0%** recall of stock `linsearch` hits (494 / 494; 493 / 494
    identical across all 12 `.m8` columns), plus 3,025 additional valid `E <= 1e-3` hits retained
    (stock `easy-linsearch` requires `--seed-sub-mat blosum62.out` to avoid a k-mer alphabet
    mismatch and drops high-coverage ungapped hits before `swapresults`).
  - `ur50_10k x sprot`: **99.7%** recall of stock `linsearch` hits (1,628 / 1,633; 1,620 / 1,628
    identical across all 12 `.m8` columns), plus 18,644 additional valid `E <= 1e-3` hits.
  - `linsearch` (DB mode + `convertalis`) and `easy-linsearch` are **byte-identical**.
- Determinism & cross-backend parity: GPU (CUDA 13), GPU (CUDA 12), `CUDA_VISIBLE_DEVICES=""`
  fallback, and `--device cpu` produce **byte-identical** outputs across all 4 workflows;
  `--threads 1`, `--threads 16`, and `taskset -c 0 --threads 8` are **byte-identical**.

Comparison scripts: `tools/compare_m8.py`, `tools/compare_clusters.py`.

### Opt-in MMseqs2 18-8cc5c linear search

```bash
FASTBIO_LINSEARCH_STOCK=1 mmseqs-fast easy-linsearch query.fa target.fa result.m8 tmp \
    --seed-sub-mat blosum62.out --threads 4
```

This experimental FASTA mode selects one target per seed using upstream's signed
16-bit ordering. It excludes a query if any reverse ungapped hit passes the
coverage and score filters. It requires the defaults `--result-direction 1` and
`--max-seqs 0`. The query seed index grows with the query set. Leaving the variable
unset or setting it to `0` preserves the usual behavior. DB-mode `linsearch` is unchanged.

On the upstream example FASTAs, the four-thread CPU run matched the one-thread
stock file byte for byte (279 rows). Multithreaded stock runs can reorder rows.
Report complete-row agreement separately from byte equality. Full Swiss-Prot
parity is unverified.

## Build

```bash
cargo build --release                 # bin: target/release/mmseqs-fast
tools/build_cuda.sh <outdir>          # libmmseqs_fast_cuda.so (CUDA 13) + libmmseqs_fast_cuda_cu12.so (CUDA 12)
cargo test --release
```

Install layout: `bin/mmseqs-fast`, `bin/mmseqs` (wrapper), `lib/libmmseqs_fast_cuda*.so`.
The CUDA shim is looked up in `$MMSEQS_FAST_CUDA_LIB`, then `<exe_dir>/../lib/`, then
`<exe_dir>/`. CUDA 13 shim: sm_75/80/86/89/90/120 + compute_120 PTX; CUDA 12 shim:
sm_75–90 + compute_90 PTX. The device code lives in the standard `.nv_fatbin` section
(`cuobjdump --list-elf` lists it).

## License

MIT (see `LICENSE`). `src/cluster/CovSeqid*.lib`, `data/blosum62.out` and `data/VTML80.out`
are copied from MMseqs2 and used under its MIT license; see `NOTICE.md`.
