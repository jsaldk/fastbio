# gmap-fast

> **Original Tool Credit:** This clean-room MIT-licensed native implementation is a drop-in runtime-accelerated replacement for **GMAP/GSNAP** (`2019-09-12`) by **Thomas D. Wu** and **Colin K. Watanabe** (*Bioinformatics* 2005, https://doi.org/10.1093/bioinformatics/bti310; GSNAP: Wu & Nacu, *Bioinformatics* 2010, https://doi.org/10.1093/bioinformatics/btq057; upstream repository: http://research-pub.gene.com/gmap/). All scientific credit belongs to the original authors. Please cite their papers!

Clean-room pure Rust (zero external crate dependencies) + C11 runtime-dispatched SIMD (`AVX-512` / `AVX2` / `scalar`) + opt-in dual CUDA 13/12 native replacement for `gmap_build`, `gmap`, and `gsnap`.

- **License:** MIT (clean-room; zero upstream GPL/C code copied).
- **Default mode:** Pure CPU (`--device cpu --simd auto`), `0 MiB` VRAM, `0` `libcuda` hits in `LD_DEBUG=libs`.
- **Dynamic libraries (`ldd`):** `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` only (CUDA `.so` shims: `libc.so.6` only via pure C Driver API).
- **AVX-512 safety:** Strictly unaligned loads/stores (`_mm512_loadu_*` / `_mm512_maskz_loadu_epi8`); verified `0` aligned ZMM memory ops in `objdump`.

## Benchmarks (Matched Whole-Command Wall Time)

Benchmark fixture: 6 chromosomes (6 Mb total), 300 multi-exon genes (3–6 exons, introns 100–4,000 bp; canonical `GT-AG` 90%, `GC-AG` 7%, `AT-AC` 3%, `+`/`-` strands), 2,000 cDNAs (0.2% noise), 50,000 single-end 150 bp RNA-seq reads (50% junction-spanning, 0.2% noise), and 50,000 paired-end 150 bp pairs (100,000 reads total).

CPU host: AMD EPYC 7452 (AVX2). GPU host: NVIDIA A40 (`sm_86`, host CPU AVX2). Baseline: stock GMAP/GSNAP (`2019-09-12`).

```text
Workload                        Mode       Speedup  Wall Before -> After  RSS Before -> After   Accuracy / Parity
------------------------------  ---------  -------  --------------------  --------------------  -----------------------------------------
gmap_build (6 Mb, k=15)         CPU        6.73x    6.950s -> 1.033s      337.0 MB -> 268.0 MB  Self-contained GMF1 index
gmap 2k cDNAs (-f samse)        CPU 1t     19.84x   13.361s -> 0.674s     199.0 MB -> 226.0 MB  map 100.00%, coord 100.00%, jF1 99.74% (stock 99.74%)
gmap 2k cDNAs (-f samse)        CPU 16t    5.00x    1.231s -> 0.246s      441.4 MB -> 226.0 MB  map 100.00%, coord 100.00%, jF1 99.74% (stock 99.74%)
gsnap 50k SE (-A sam -N 1)      CPU 1t     2.55x    7.320s -> 2.874s      191.0 MB -> 226.0 MB  map 99.82%, coord 98.19% (stock 79.54%), jF1 97.83% (stock 63.89%)
gsnap 50k SE (-A sam -N 1)      CPU 16t    1.62x    0.922s -> 0.570s      199.0 MB -> 226.0 MB  jPrec 99.99% (1 FP), jRec 95.77%, 1t==16t SHA-256 exact
gsnap 50k PE (-A sam -N 1)      CPU 16t    1.16x    1.218s -> 1.048s      206.0 MB -> 229.0 MB  map 99.72%, proper 99.44% (stock 100.00%)
```

## Parity & Determinism

- `1t == 16t`: **bit-exact** (`75d329e4358006d0...`).
- `--simd auto == avx2 == scalar`: **bit-exact**.
- CPU == CUDA 13 == CUDA 12 (SE smoke via pure C Driver API): **bit-exact**.
- Oversubscription (`taskset -c 0 ... -t 8`): completes in `2.867s` with zero livelock.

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

# Optional SIMD / CUDA controls (--device cpu|cuda|gpu|auto; CPU is default)
gsnap-fast --simd avx512 --device cpu ...
gsnap-fast --device auto ...   # stays on CPU default
gsnap-fast --device cuda ...   # loads libgmap_fast_cuda.so / _cu12.so via dlopen
```

## Changes in v0.2.0

- **3-exon / 2-intron (`M-N-M-N-M`) spliced alignment** in `gsnap-fast`: decoupled $O(D_{left}+D_{right})$ middle-exon chaining plus 1-intron-to-2-intron terminal extension.
- **Short canonical terminal overhang rescue (`8–28 bp`)** for `GT-AG`, `GC-AG`, and `AT-AC` (plus reverse complements), with tie rejection for `<12 bp` overhangs and dense-seeding fallback (`step=2`).
- **Results vs v0.1.0** (same 6 Mb / 300-gene / 50k SE & PE fixture):
  - `gsnap` SE map rate: `96.26%` → `99.82%`
  - `gsnap` SE `jF1`: `93.71%` → `97.83%` (`jPrec 99.99%`, `1` FP out of `8,135` predicted junctions)
  - `gsnap` PE proper-pair rate: `90.03%` → `99.44%`
- **CLI & ABI polish:** `--device {cpu,gpu,cuda,auto}` (CPU default) and pure C Driver API CUDA 13/12 `.so` shims (`libc.so.6` only, zero `libstdc++`).

## Limitations (v0.2.0)

- Uses a self-contained fast binary index (`<dir>/<db>/<db>.gmf`) built by `gmap_build-fast`; does not read legacy GMAP `.ref153offsets64meta` index files directly.
- `gsnap-fast` novel splicing supports 1-intron (`M-N-M`) and 2-intron (`M-N-M-N-M`) spliced reads plus canonical `8–28 bp` terminal overhang rescue; reads with `<8 bp` terminal overhangs or 3+ introns inside a single 150 bp read account for the remaining ~0.18% unmapped SE reads.
- Paired-end CUDA mode is slower than CPU 16t on small genomes (6 Mb) because per-chunk device allocations and host-device transfers dominate; use the default `--device cpu` unless running large candidate batches.
- Output formats implemented: `samse`/`sam`, `gff3_gene`, `psl`, and default human-readable path summary.
- Live Xeon AVX-512 runtime execution verified on an Intel Xeon Platinum 8480C host (`4/4` bit-exact SHA-256 across `auto/avx512/avx2/scalar`; `gmap-fast` binary verified via `objdump` for `0` aligned ZMM memory ops).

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
