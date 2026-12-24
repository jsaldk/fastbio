# gffread-fast

**Original Tool:** `gffread` & `cuffcompare` (Cufflinks v2.2.1)
**Original Authors:** Geo Pertea, Cole Trapnell, Steven L. Salzberg, Lior Pachter, and contributors
**Paper:** Pertea, G. & Pertea, M. (2020) *GFF Utilities: GffRead and GffCompare*, F1000Research 9:304 (`https://doi.org/10.12688/f1000research.23297.2`); Trapnell, C. et al. (2010) *Nature Biotechnology* 28:511–515 (`https://doi.org/10.1038/nbt.1621`)
**Upstream License:** Boost Software License 1.0 (Cufflinks v2.2.1)

> This native implementation is a clean-room MIT rewrite provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!

`gffread-fast` v0.2.0 is a zero-dependency (std-only Rust + C11 AVX-512/AVX2/scalar + optional `dlopen` dual CUDA 13/12) drop-in multi-call binary replacing both **`gffread`** and **`cuffcompare`**. It supports zero-copy `mmap`, pure-Rust gzip auto-decompression, fast `.fai` indexing, zero-retention streaming spliced exon/CDS extraction, standard-code protein translation, byte-level GFF3/GTF/BED conversion, filtering, and `O(N_q + N_r)` active-sweep exon/intron-chain transcript comparison.

## What's New in v0.2.0

- Zero-copy byte-level GFF3/GTF attribute scanner, borrow-based ID lookup, Fx-style fast hashing, and single-entry `seqid`/`source`/`score` caches.
- Streaming zero-retention FASTA extraction (`-w`, `-x`, `-y`) in both 1t and bounded batch-parallel Nt modes, cutting peak RSS by ~40–49% and removing per-transcript heap allocations.
- `O(N_q + N_r)` active-sweep transcript matching, flat CSR intron storage, and single-pass interval merging in `cuffcompare`.
- SIMD newline scanning inside FASTA loading and buffered byte-level GFF3/GTF/BED12 writers.

## Performance & Parity (vs Cufflinks v2.2.1)

Measured on a 10 Mbp, 10-chromosome genome with 50,000 and 100,000 multi-exon coding transcripts (plus 50,000 query transcripts for `cuffcompare`) on an AMD EPYC 7452 CPU node (AVX2).

| Mode | Workload | Speedup vs Stock | Time Stock -> v0.1.0 -> v0.2.0 | RAM Stock -> v0.1.0 -> v0.2.0 | Parity |
|---|---|---:|---|---|---|
| CPU (`avx2`, 1t) | `gffread 50k -w -x -y` | **5.06x** | `1.82s -> 0.69s -> 0.36s` | `71.4 -> 158.9 -> 87.2 MiB` | **100.00% SHA-256 vs v0.1.0** |
| CPU (`avx2`, 1t) | `gffread 100k -w -x -y` | **5.42x** | `3.85s -> 1.40s -> 0.71s` | `138.6 -> 304.4 -> 154.3 MiB` | **100.00% SHA-256 vs v0.1.0** |
| CPU (`avx2`, 16t) | `gffread 100k -w -x -y` | **5.35x** | `3.85s -> 1.55s -> 0.72s` | `138.6 -> 301.1 -> 180.7 MiB` | **100.00% SHA-256 (`1t == 16t`)** |
| CPU (`avx2`, 1t) | `gffread 50k -T -o` | **5.38x** | `1.56s -> 0.54s -> 0.29s` | `68.9 -> 80.7 -> 73.7 MiB` | **100.00% SHA-256 vs v0.1.0** |
| CPU (`avx2`, 1t) | `gffread 50k -C -J -V -o` | **5.00x** | `1.35s -> 0.49s -> 0.27s` | `69.8 -> 88.0 -> 87.5 MiB` | **100.00% byte-exact body** |
| CPU (`avx2`, 1t) | `cuffcompare 50k -r` | **16.39x** | `11.64s -> 1.15s -> 0.71s` | `121.9 -> 136.7 -> 144.6 MiB` | **50,000/50,000 (100.00%)** |

All CPU (`1t`, `16t`, `scalar`, `avx2`, `auto`) runs produce **100% identical SHA-256 digests**. Default `--device cpu` loads **0** CUDA/NVIDIA shared libraries (`LD_DEBUG=libs`). Optional dual CUDA 13 / CUDA 12 runtime-loaded shims remain ABI-compatible (`libc.so.6` only, zero `libstdc++`).

## Drop-In Usage

```sh
# Extract spliced transcripts, CDS, and translated proteins
gffread input.gff3 -g genome.fa -w exons.fa -x cds.fa -y proteins.fa

# Convert GFF3 to GTF
gffread input.gff3 -T -o output.gtf

# Filter coding, complete-CDS, no-in-frame-stop transcripts
gffread input.gff3 -g genome.fa -C -J -V -o filtered.gff3

# Compare query transcripts against a reference annotation
cuffcompare -r ref.gtf -o outprefix query.gtf

# Optional FastBio flags
gffread input.gff3 -g genome.fa -w exons.fa --device auto --simd auto --threads 8
```

## Build

```sh
# CPU binary (zero external crate dependencies; links only libc + libgcc_s)
cargo build --release
cargo test --release

# Optional dual CUDA 13 / CUDA 12 runtime-loaded shims (links only libc.so.6)
./scripts/build_cuda.sh dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT License (see `LICENSE`).
