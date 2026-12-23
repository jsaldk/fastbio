# mmseqs-fast

| | |
|---|---|
| **Original Tool** | [MMseqs2](https://github.com/soedinglab/MMseqs2) release 18-8cc5c (`easy-search`, `easy-cluster`, `easy-linclust`, `createdb`, `search`, `convertalis`) |
| **Original Authors** | Martin Steinegger, Johannes Söding and the MMseqs2 Development Team (Söding lab, MPI for Multidisciplinary Sciences; Steinegger lab, Seoul National University) |
| **Papers** | Steinegger M, Söding J (2017). *MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets.* Nat Biotechnol 35: 1026–1028. [doi:10.1038/nbt.3988](https://doi.org/10.1038/nbt.3988) · Steinegger M, Söding J (2018). *Clustering huge protein sequence sets in linear time.* Nat Commun 9: 2542. [doi:10.1038/s41467-018-04964-5](https://doi.org/10.1038/s41467-018-04964-5) |
| **Upstream License** | MIT (MMseqs2 Development Team) |

This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their papers!

`mmseqs-fast` is a clean-room Rust + C SIMD (AVX-512/AVX2) + CUDA reimplementation of the
MMseqs2 protein search and clustering workflows. It accepts MMseqs2 command lines (same module
names, positional arguments and option syntax) and reproduces upstream results: same hits,
scores, E-values and alignment columns for `easy-search`, and the same cluster assignments for
`easy-cluster` / `easy-linclust`. Everything runs in memory; `tmpDir` is accepted and created
but not used. The binary links only `libc`, `libm` and `libgcc_s`; CUDA support is a small
shim loaded at run time with `dlopen` (CUDA 13 build, with a CUDA 12 build as fallback).

## Usage

```bash
mmseqs-fast easy-search   query.fasta target.fasta result.m8 tmp --threads 16
mmseqs-fast easy-cluster  seqs.fasta clu tmp --min-seq-id 0.5 -c 0.8
mmseqs-fast easy-linclust seqs.fasta lin tmp --threads 16
# GPU: easy-linclust (auto when >=80k non-self SW pairs) & easy-search --prefilter-mode 1
mmseqs-fast easy-linclust seqs.fasta lin tmp --threads 16 --device auto
mmseqs-fast easy-search   query.fasta target.fasta result.m8 tmp --prefilter-mode 1 --device gpu
```

`wrappers/mmseqs` is a drop-in `mmseqs` command (`mmseqs easy-linclust ...`) that runs
`mmseqs-fast` with the same arguments. With `--device auto` (the default), GPU acceleration
engages automatically for `easy-linclust` when `>= 80,000` non-self Smith-Waterman pairs remain
after diagonal rescoring (avoiding CUDA init overhead on small/sparse inputs) and for
`easy-search --prefilter-mode 1`, whenever a usable CUDA GPU is found; otherwise the identical
CPU SIMD path runs. As upstream does, `easy-search` turns on backtraces (`-a`) automatically when
`--format-output` asks for `cigar`, `qaln`, `taln` or `ppos`.

### Unsupported options

These options are rejected up front: `mmseqs-fast` prints `Error: ...` on stderr and exits
with code 1, without running a different computation and without writing output.

| Option / value | Modules |
|---|---|
| `--gap-open` other than 11, `--gap-extend` other than 1 | all |
| `--score-bias` other than 0 | all |
| `--alignment-mode 4` (ungapped alignment) | all |
| `--sub-mat` other than `blosum62.out`, `--seed-sub-mat` other than `VTML80.out`, `--alph-size` other than 21 | all |
| `-k` other than 0 (auto), 5, 6, 7 with the k-mer prefilter | easy-search / search (`--prefilter-mode 0`), easy-cluster |
| `--prefilter-mode` 3 or higher | easy-search / search |
| `--prefilter-mode` 1 or 2 | easy-cluster |
| `--cluster-reassign 1`, `--single-step-clustering`, `--cluster-steps 0` | easy-cluster |
| `--mask 1` | easy-linclust |
| `--format-mode` other than 0 or 4; `--format-output` columns `qset`, `qsetid`, `tset`, `tsetid`, `taxid`, `taxname`, `taxlineage` | easy-search, convertalis |
| unknown option names | all |

Options that only control upstream's on-disk databases or MPI (`--split*`, `--db-load-mode`,
`--compressed`, `--remove-tmp-files`, `--createdb-mode`, ...) are accepted and have no effect.

## Speed (Before → After vs MMseqs2 18-8cc5c)

Matched head-to-head wall time (median of 3 runs) and peak RSS on identical hardware and thread
counts. Inputs: `sprot_100k` (100,000 Swiss-Prot seqs), `ur50_344k` (343,902 UniRef50 seqs),
`sprot` (575,748 Swiss-Prot seqs, 209 M residues). Every `easy-linclust` output below matches
MMseqs2 18-8cc5c with **100.00% identical representatives (`ARI = 1.0`)**, and CPU, GPU (CUDA 13
& CUDA 12), `--device auto`, `--threads 1`, and `--threads 16` are **byte-identical**.

### `easy-linclust` — CPU (AMD EPYC, AVX2, matched 16t & 1t, median of 3)

```text
Workload                        Threads   MMseqs2    mmseqs-fast (CPU)   Speedup   RAM (MMseqs2 -> fast)
easy-linclust  ur50_344k         1t       30.00 s      2.78 s            10.8x     355 MB -> 447 MB
easy-linclust  ur50_344k        16t        7.31 s      0.83 s             8.8x     386 MB -> 447 MB
easy-linclust  sprot_100k       16t        3.05 s      0.67 s             4.6x     129 MB -> 159 MB
easy-linclust  sprot_100k        1t       17.29 s      4.85 s             3.6x     128 MB -> 145 MB
easy-linclust  sprot (575k)     16t       15.40 s      3.61 s             4.3x     686 MB -> 863 MB
easy-linclust  sprot (575k)      1t       89.88 s     26.36 s             3.4x     676 MB -> 798 MB
easy-linclust  sprot (k40/0.7)  16t       16.52 s      4.59 s             3.6x     968 MB -> 1.12 GB
```

### `easy-linclust` — GPU (CUDA 13 & CUDA 12, matched 16 host threads, median of 3)

```text
Hardware                         Workload                 MMseqs2 (CPU)   CPU mode   GPU (CU13 / CU12)    Speedup vs MMseqs2
NVIDIA RTX A5000 + Xeon (16t)    sprot (575k)             17.12 s         4.83 s     3.30 s / 2.98 s      5.2x / 5.7x
NVIDIA RTX A5000 + Xeon (16t)    sprot_100k                3.63 s         0.86 s     0.86 s / 1.37 s      4.2x
NVIDIA L40 + EPYC (16t)          sprot (575k)             15.40 s         3.61 s     3.09 s / 3.11 s      5.0x / 5.0x
NVIDIA L40 + EPYC (16t)          sprot (k40, id 0.7)      16.52 s         4.59 s     3.74 s (CU13)        4.4x
NVIDIA L40 + EPYC (16t)          ur50_344k (--device auto) 7.31 s         0.83 s     0.85 s (auto->CPU)   8.6x
```

### `easy-search` & `easy-cluster` (Reference Benchmarks)

```text
GPU: easy-search ur50_1k x sprot --prefilter-mode 1, --threads 16, AMD EPYC + NVIDIA A40
MMseqs2 (CPU)                     273.34 s
mmseqs-fast --device cpu          123.95 s   2.2x
mmseqs-fast --device gpu (CU13)    25.03 s   10.9x  (prefilter 21.8 s of it)
mmseqs-fast --device gpu (CU12)    25.35 s   10.8x

CPU: AMD EPYC (AVX2), --threads 16 / 32 (honest tracking of non-linclust paths)
easy-search    ur50_1k x sprot (16t)          8.82 s  (25,904/25,904 lines 100% identical)
easy-cluster   sprot_100k (16t)              23.42 s -> 19.60 s (1.19x, 100.0% exact)
easy-cluster   sprot (16t)                  100.90 s (99.9997% exact, 69,173==69,173 clusters)
```

`easy-linclust` achieves **3.4–10.8x** matched CPU speedup and **4.4–5.7x** GPU speedup on full
Swiss-Prot via SIMD FASTA loading (`fasta_avx2/avx512.c`), SIMD reduced-alphabet rolling k-mer
extraction (`kmer_avx2/avx512.c`) + cache-blocked MSD radix sort (`psort.rs`), SIMD diagonal
rescoring (`rescore_avx2/avx512.c`), AVX-512/AVX2 Smith-Waterman (`sw_avx2/avx512.c`), and
overlapped GPU striped Smith-Waterman (`cuda/linclust.cu`) with exact IEEE-754 FMA composition
bias. The default k-mer `easy-search` (`--prefilter-mode 0`) and cascaded `easy-cluster` paths
remain closer to parity (`0.5–1.3x`) and are reported honestly above.

## Parity (vs MMseqs2 18-8cc5c, same inputs and parameters)

- `easy-search` (QUERY x DB, ur50_1k x sprot, ur50_10k x sprot, ur50_1k x sprot `--prefilter-mode 1`):
  100% of result lines identical (12,901 / 25,904 / 260,321 / 31,715 lines). Only the order of
  query blocks differs (upstream order depends on its thread merge).
- `easy-linclust` (sprot_100k, sprot, ur50_344k) and `easy-cluster` (sprot_100k, ur50_100k):
  100% of members have the same representative; same cluster counts; same representative set.
- `easy-cluster sprot`: 575,746 / 575,748 members (99.9997%) have the same representative
  (P02897 and Q70XV6 are assigned to a different cluster); 69,173 clusters in both; same
  representative set.
- Non-default options, on a 30,000-sequence mix of Swiss-Prot sequences and mutated or
  truncated duplicates: 100% of members have the same representative and the cluster counts
  match for `easy-cluster` with `--min-seq-id 0.3 -c 0.5` (9,302 clusters), the same with
  `--cluster-mode 1` (9,135), and `--min-seq-id 0.5 -c 0.8` (16,908). The same holds for
  `easy-linclust` with default options (25,709), `--cov-mode 1` (24,182), `-c 0.9 --cov-mode 2`
  (26,397), and `-c 0.9 --cov-mode 2 --min-seq-id 0.7 --kmer-per-seq 40` (23,245).
  `easy-search --format-output ...,cigar,qaln,taln` (no `-a`): 12,901 / 12,901 lines identical.
- GPU (CUDA 13), GPU (CUDA 12), `CUDA_VISIBLE_DEVICES=""` fallback and `--device cpu` give
  byte-identical output; `--threads 1`, `--threads 8` and `taskset -c 0 --threads 8` give
  byte-identical output.

Comparison scripts: `tools/compare_m8.py`, `tools/compare_clusters.py`.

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
