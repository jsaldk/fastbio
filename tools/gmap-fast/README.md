# gmap-fast

> **Original Tool Credit:** This clean-room MIT-licensed native implementation is a drop-in runtime-accelerated replacement for **GMAP/GSNAP** (`2019-09-12`) by **Thomas D. Wu** and **Colin K. Watanabe** (*Bioinformatics* 2005, https://doi.org/10.1093/bioinformatics/bti310; GSNAP: Wu & Nacu, *Bioinformatics* 2010, https://doi.org/10.1093/bioinformatics/btq057; upstream repository: http://research-pub.gene.com/gmap/). All scientific credit belongs to the original authors. Please cite their papers!

Clean-room pure Rust (zero external crate dependencies) + C11 runtime-dispatched SIMD (`AVX-512` / `AVX2` / `scalar`) + opt-in dual CUDA 13/12 native replacement for `gmap_build`, `gmap`, and `gsnap`.

- **License:** MIT (clean-room; zero upstream GPL/C code copied).
- **Default mode:** Pure CPU (`--device cpu --simd auto`), `0 MiB` VRAM, `0` `libcuda` hits in `LD_DEBUG=libs`.
- **Dynamic libraries (`ldd`):** `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` only.
- **AVX-512 safety:** Strictly unaligned loads/stores (`_mm512_loadu_*` / `_mm512_maskz_loadu_epi8`); verified `0` aligned ZMM memory ops in `objdump`.

## Benchmarks (Matched Whole-Command Wall Time)

Benchmark fixture: 6 chromosomes (6 Mb total), 300 multi-exon genes (3–6 exons, introns 100–4,000 bp; canonical `GT-AG` 90%, `GC-AG` 7%, `AT-AC` 3%, `+`/`-` strands), 2,000 cDNAs (0.2% noise), 50,000 single-end 150 bp RNA-seq reads (50% junction-spanning, 0.2% noise), and 50,000 paired-end 150 bp pairs (100,000 reads total).

CPU host: AMD EPYC 7452 (AVX2). GPU host: NVIDIA A40 (`sm_86`, host CPU AVX2). Baseline: stock GMAP/GSNAP (`2019-09-12`).

```text
Workload                        Mode       Speedup  Wall Before -> After  RSS Before -> After   Accuracy / Parity
------------------------------  ---------  -------  --------------------  --------------------  -----------------------------------------
gmap_build (6 Mb, k=15)         CPU        7.47x    7.224s -> 0.968s      337.0 MB -> 268.0 MB  Self-contained GMF1 index
gmap 2k cDNAs (-f samse)        CPU 1t     33.81x   16.300s -> 0.482s     199.0 MB -> 226.0 MB  map 100.00%, coord 100.00%, jF1 99.74% (stock 99.74%)
gmap 2k cDNAs (-f samse)        CPU 16t    5.75x    1.496s -> 0.260s      448.3 MB -> 226.0 MB  map 100.00%, coord 100.00%, jF1 99.74% (stock 99.74%)
gsnap 50k SE (-A sam -N 1)      CPU 1t     7.39x    8.473s -> 1.146s      190.0 MB -> 226.0 MB  map 96.26%, coord 94.04% (stock 79.54%), jF1 93.71% (stock 63.89%)
gsnap 50k SE (-A sam -N 1)      CPU 16t    2.68x    0.990s -> 0.369s      198.0 MB -> 226.0 MB  jPrec 100.00%, jRec 88.17%, 1t==16t SHA-256 exact
gsnap 50k PE (-A sam -N 1)      CPU 16t    2.75x    1.535s -> 0.558s      207.0 MB -> 228.0 MB  map 94.87%, proper 90.03% (stock 100.00%)
gsnap 50k SE (--device cuda)    GPU CU13   1.22x*   2.366s -> 1.947s      235.7 MB -> 438.9 MB  CPU==CU13 SHA-256 bit-exact (NVIDIA A40)
gsnap 50k SE (--device cuda)    GPU CU12   1.32x*   2.366s -> 1.788s      235.7 MB -> 437.9 MB  CPU==CU12 SHA-256 bit-exact (NVIDIA A40)
gsnap 50k PE (--device cuda)    GPU CU13   0.25x*   1.243s -> 4.911s      241.3 MB -> 425.4 MB  CPU==CU13 SHA-256 bit-exact (slower: H2D/D2H)
gsnap 50k PE (--device cuda)    GPU CU12   0.51x*   1.243s -> 2.418s      241.3 MB -> 424.7 MB  CPU==CU12 SHA-256 bit-exact (slower: H2D/D2H)
```

`*` GPU speedups are measured on the same NVIDIA A40 node relative to `gmap-fast --device cpu -t 16` (whole-command wall time including startup, index load, and PCIe transfers).

## Parity & Determinism

- `1t == 16t`: **bit-exact** (`a185ec96cc6daac691dba4754b87eda7c070c1626728071cc084994367a7d34c`).
- `--simd auto == avx2 == scalar`: **bit-exact**.
- Cross-node CPU (AMD EPYC AVX2 == NVIDIA A40 host CPU): **bit-exact**.
- CPU == CUDA 13 == CUDA 12 (both SE and PE): **bit-exact**.
- Oversubscription (`taskset -c 0 ... -t 8`): completes in `1.348s` with zero livelock.

## Drop-In Usage

```bash
# Build index
gmap_build-fast -D /path/to/db_dir -d mygenome -k 15 genome.fa

# Spliced cDNA alignment (SAM, GFF3, PSL, or default summary)
gmap-fast -D /path/to/db_dir -d mygenome -t 16 -f samse cdna.fa > out.sam
gmap-fast -D /path/to/db_dir -d mygenome -t 16 -f gff3_gene cdna.fa > out.gff3
gmap-fast -D /path/to/db_dir -d mygenome -t 16 -f psl cdna.fa > out.psl

# Short-read DNA & spliced RNA-seq (SE and PE)
gsnap-fast -D /path/to/db_dir -d mygenome -t 16 -A sam -N 1 reads.fq > se.sam
gsnap-fast -D /path/to/db_dir -d mygenome -t 16 -A sam -N 1 R1.fq R2.fq > pe.sam

# Optional SIMD / CUDA controls
gsnap-fast --simd avx512 --device cpu ...
gsnap-fast --device cuda ...   # loads libgmap_fast_cuda.so / _cu12.so via dlopen
```

## Limitations (v0.1.0)

- Uses a self-contained fast binary index (`<dir>/<db>/<db>.gmf`) built by `gmap_build-fast`; does not read legacy GMAP `.ref153offsets64meta` index files directly.
- `gsnap-fast` novel splicing currently detects single-junction (`M-N-M`) spliced reads with canonical (`GT-AG`, `GC-AG`, `AT-AC`) or non-canonical motifs and `>= 10 bp` overhangs; reads spanning 2+ introns inside a single 150 bp read or `< 15 bp` error-free overhangs account for the ~3.7% unmapped SE reads in the 50% junction-spanning benchmark.
- Paired-end CUDA mode is slower than CPU 16t on small genomes (6 Mb) because per-chunk `cudaMalloc`/`cudaFree` and host-device transfers dominate; use the default `--device cpu` unless running large candidate batches.
- Output formats implemented: `samse`/`sam`, `gff3_gene`, `psl`, and default human-readable path summary.
- Live Xeon AVX-512 runtime execution verified on an Intel Xeon Platinum 8480C host (`4/4` bit-exact SHA-256 across `auto/avx512/avx2/scalar`; `gmap_simd_avx512.o` verified via `objdump` for `0` aligned ZMM memory ops).

## Build

```bash
# CPU binary (pure std Rust + C11 SIMD dispatch)
cargo build --release

# Unit tests
cargo test --release

# Optional dual CUDA 13 + CUDA 12 plugins
nvcc -O3 -std=c++17 -Xcompiler -fPIC --shared \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  cuda/gmap_fast_cuda.cu -o libgmap_fast_cuda.so
```
