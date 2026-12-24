# gffread-fast

**Original Tool:** `gffread` & `cuffcompare` (Cufflinks v2.2.1)
**Original Authors:** Geo Pertea, Cole Trapnell, Steven L. Salzberg, Lior Pachter, and contributors
**Paper:** Pertea, G. & Pertea, M. (2020) *GFF Utilities: GffRead and GffCompare*, F1000Research 9:304 (`https://doi.org/10.12688/f1000research.23297.2`); Trapnell, C. et al. (2010) *Nature Biotechnology* 28:511–515 (`https://doi.org/10.1038/nbt.1621`)
**Upstream License:** Boost Software License 1.0 (Cufflinks v2.2.1)

> This native implementation is a clean-room MIT rewrite provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their papers!

`gffread-fast` is a zero-dependency (std-only Rust + C11 AVX-512/AVX2/scalar + optional `dlopen` dual CUDA 13/12) drop-in multi-call binary replacing both **`gffread`** and **`cuffcompare`**. It supports zero-copy `mmap`, pure-Rust gzip auto-decompression, fast `.fai` indexing, spliced exon/CDS extraction, standard-code protein translation, GFF3/GTF/BED conversion, filtering, and exon/intron-chain transcript comparison.

## Performance & Parity (vs Cufflinks v2.2.1)

Measured on a 10 Mbp, 10-chromosome genome with 50,000 and 100,000 multi-exon coding transcripts (plus 50,000 query transcripts for `cuffcompare`).

| Mode | Workload | Speedup | Time Before -> After | RAM Before -> After | Parity |
|---|---|---:|---|---|---|
| CPU (`avx2`, 1t) | `gffread 50k -w -x -y` | **2.04x** | `1.288s -> 0.630s` | `66.5 -> 106.5 MiB` | **100.00% byte-exact** |
| CPU (1t) | `gffread 100k -w -x -y` | **2.65x** | `3.030s -> 1.142s` | `127.8 -> 202.6 MiB` | **100.00% byte-exact** |
| CPU (16t) | `gffread 100k -w -x -y` | **2.22x** | `3.030s -> 1.365s` | `127.8 -> 198.6 MiB` | **100.00% byte-exact** |
| CPU | `gffread 50k -T -o` | **2.10x** | `1.105s -> 0.527s` | `65.5 -> 63.8 MiB` | **100.00% byte-exact** |
| CPU | `gffread 50k -C -J -V -o` | **2.42x** | `1.109s -> 0.459s` | `66.0 -> 77.0 MiB` | **100.00% byte-exact** |
| CPU | `cuffcompare 50k -r` | **1.38x** | `2.509s -> 1.815s` | `162.6 -> 128.0 MiB` | **50,000/50,000 (100.00%)** |
| GPU (CU12, A5000) | `gffread 100k -w -x -y` | **2.01x** | `3.030s -> 1.507s` | n/r (CPU host offload) | **100.00% SHA-256 bit-exact** |
| GPU (CU13, L40) | `gffread 100k -w -x -y` | **1.89x** | `3.030s -> 1.604s` | n/r (CPU host offload) | **100.00% SHA-256 bit-exact** |

All CPU (`1t`, `16t`, `scalar`, `avx2`, `taskset -c 0 --threads 8 --device auto`) and GPU (CUDA 12 RTX A5000 + CUDA 13 L40) runs produce **100% identical SHA-256 digests**. Default `--device cpu` loads **0** CUDA/NVIDIA shared libraries (`LD_DEBUG=libs`).

## Drop-In Usage

```sh
# Extract spliced transcripts, CDS, and translated proteins (byte-exact with Cufflinks gffread)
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
