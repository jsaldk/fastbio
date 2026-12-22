# clustalw-fast

A clean-room, zero-dependency, drop-in Rust + C11 SIMD (`AVX-512` / `AVX2` / scalar runtime dispatch) + multi-threaded replacement for **ClustalW 2.1**, delivering **up to 68x faster** multiple sequence alignments while producing **100% byte-identical** alignments and `.dnd` guide trees.

> **Upstream Credit & License**
> - **Original tool:** ClustalW 2.1 (ClustalW2)
> - **Original authors:** Mark A. Larkin, Gordon Blackshields, Nigel P. Brown, R. Chenna, Paul A. McGettigan, Hamish McWilliam, Franck Valentin, Iain M. Wallace, Andreas Wilm, Rodrigo Lopez, Julie D. Thompson, Toby J. Gibson, and Desmond G. Higgins
> - **Original paper:** Larkin et al., *Clustal W and Clustal X version 2.0*, Bioinformatics 23(21):2947–2948 (2007), DOI: [10.1093/bioinformatics/btm404](https://doi.org/10.1093/bioinformatics/btm404)
> - **Original repository / homepage:** <http://www.clustal.org/clustal2/>
> - **License:** GNU Lesser General Public License v3.0 (`LGPL-3.0`, see [LICENSE](LICENSE)). Copyright (c) 2026 jsaldk.

## Benchmark Summary (CPU)

Measured as the median of 3–5 interleaved runs on AMD EPYC 7452 (AVX2, Linux x86_64) comparing unmodified ClustalW 2.1 (single-threaded) against `clustalw-fast` at matched `1t` and `16t`. Peak RSS measured with `/usr/bin/time -v`.

```text
Workload                 ClustalW 2.1 (1t)   clustalw-fast (1t)        clustalw-fast (16t)        Parity (.aln & .dnd)
------------------------ ------------------- ------------------------- -------------------------- --------------------
prot_50x200 (default)    0.865s  (4.0 MiB)   0.209s  (4.1x, 2.0 MiB)   0.056s (15.6x,  2.0 MiB)   100% byte-identical
prot_100x250 (default)   4.263s  (5.0 MiB)   0.983s  (4.3x, 3.0 MiB)   0.130s (32.8x,  3.0 MiB)   100% byte-identical
prot_100x250 (UPGMA)     4.312s  (5.0 MiB)   0.995s  (4.3x, 3.0 MiB)   0.141s (30.5x,  3.0 MiB)   100% byte-identical
dna_100x400 (default)    7.584s  (3.0 MiB)   1.849s  (4.1x, 3.0 MiB)   0.236s (32.2x, 12.0 MiB)   100% byte-identical
prot_200x300 (QUICKTREE) 2.127s  (4.0 MiB)   1.541s  (1.4x, 3.0 MiB)   0.220s  (9.6x,  6.0 MiB)   100% byte-identical
prot_200x300 (default)  24.580s  (4.0 MiB)   4.639s  (5.3x, 3.0 MiB)   0.406s (60.6x,  6.0 MiB)   100% byte-identical
prot_300x300 (default)  56.630s  (4.0 MiB)  10.326s  (5.5x, 4.0 MiB)   0.829s (68.3x,  9.0 MiB)   100% byte-identical
```

- **Byte-identical across thread counts & ISAs:** `-THREADS=1`, `-THREADS=4`, `-THREADS=16`, and `CLUSTALW_SIMD=scalar` vs `avx2` produce identical bytes for both alignments and `.dnd` trees.
- **Format & option parity:** Verified 100% byte-identical against ClustalW 2.1 across all 7 output formats (`CLUSTAL`, `FASTA`, `PHYLIP`, `NEXUS`, `PIR`, `GCG`, `GDE`), protein matrices (`GONNET`, `BLOSUM`, `PAM`, `ID`), DNA matrices (`IUB`, `CLUSTALW`), `-QUICKTREE`, `-CLUSTERING=NJ|UPGMA`, `-OUTORDER=ALIGNED|INPUT`, `-ENDGAPS`, `-NOPGAP`, `-NOHGAP`, `-MAXDIV`, `-USETREE`, `-NEWTREE`, `-SEQNOS=ON`, `-CONVERT`, `-TREE` (`.ph`, `-KIMURA`, `-TOSSGAPS`, `-OUTPUTTREE=DIST`, `-PIM`), and `-BOOTSTRAP` (`.phb` with `-SEED` and `-BOOTLABELS=NODE|BRANCH`).

## Drop-in Usage

`clustalw-fast` accepts identical ClustalW 2.1 command-line flags (case-insensitive `-KEY=VALUE` / `-FLAG`, plus optional `.gz` input support and thread control):

```bash
# Default multiple sequence alignment (auto-scales up to min(cores, 16) threads)
clustalw-fast -INFILE=family.fa -OUTFILE=family.aln

# Explicit thread count (-THREADS=N, --threads N, or CLUSTALW_THREADS env var)
clustalw-fast -INFILE=family.fa -OUTFILE=family.aln -THREADS=16

# Fast k-tuple guide tree, FASTA output, UPGMA clustering
clustalw-fast -INFILE=family.fa -QUICKTREE -CLUSTERING=UPGMA -OUTPUT=FASTA -OUTFILE=family.afa

# Align using an existing guide tree, or build a phylogenetic tree with bootstrap
clustalw-fast -INFILE=family.fa -USETREE=family.dnd -OUTFILE=family.aln
clustalw-fast -INFILE=family.aln -TREE -KIMURA -TOSSGAPS -PIM
clustalw-fast -INFILE=family.aln -BOOTSTRAP=1000 -SEED=111
```

A drop-in `wrappers/clustalw2` launcher is included for pipelines invoking `clustalw2` directly.

## Architecture Highlights

- **Exact 8-way AVX2 / 16-way AVX-512 Stage 1 Pairwise DP:** Vectorizes all three passes of ClustalW 2.1's Myers–Miller pairwise alignment (forward Smith–Waterman, reverse pass, and breadth-first batched midpoint `diff` with additive match counting) in L1-resident SIMD lanes with runtime CPUID/XGETBV dispatch (`avx512` -> `avx2` -> `scalar`), plus lock-free multi-threaded work distribution across all $N(N-1)/2$ pairs.
- **SIMD Profile-Profile Scoring & Parallel Guide-Tree Waves:** Uses AVX2/AVX-512 `vpmaddwd` profile-profile score matrices and executes independent subtrees of the Neighbor-Joining / UPGMA guide tree concurrently while preserving exact ClustalW 2.1 progressive alignment semantics (Gonnet series selection, Pascarella & hydrophilic gap penalties, delayed divergent sequences).
- **Zero External Shared Libraries:** Single static-like ~790 KB native binary linking only `libc`, `libm`, `libgcc_s`, and `ld-linux` (pure-Rust `flate2`/`miniz_oxide` for optional `.gz` inputs; zero `libstdc++`, zero `libz.so`).
- **Environment Controls:**
  - `CLUSTALW_THREADS=<N>`: default worker thread count when `-THREADS` / `--threads` is not passed.
  - `CLUSTALW_SIMD=scalar|avx2|avx512`: override runtime SIMD dispatch for verification.

## Building from Source

Requires Rust (`cargo` / `rustc`) and a C11 compiler (`gcc` or `clang`):

```bash
cargo build --release
cargo test --release
```

The compiled binary is written to `target/release/clustalw-fast`.
