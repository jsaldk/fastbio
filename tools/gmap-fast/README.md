# gmap-fast

> **Original Tool Credit:** This clean-room MIT-licensed native implementation is a drop-in runtime-accelerated replacement for **GMAP/GSNAP** (`2019-09-12`) by **Thomas D. Wu** and **Colin K. Watanabe** (*Bioinformatics* 2005, https://doi.org/10.1093/bioinformatics/bti310; GSNAP: Wu & Nacu, *Bioinformatics* 2010, https://doi.org/10.1093/bioinformatics/btq057; upstream repository: http://research-pub.gene.com/gmap/). All scientific credit belongs to the original authors. Please cite their papers!

Clean-room pure Rust (zero external crate dependencies) + C11 runtime-dispatched SIMD (`AVX-512` / `AVX2` / `scalar`) + opt-in dual CUDA 13/12 native replacement for `gmap_build`, `gmap`, and `gsnap`.

- **License:** MIT (clean-room; zero upstream GPL/C code copied).
- **Default mode:** Pure CPU (`--device cpu --simd auto`), `0 MiB` VRAM, `0` `libcuda` hits in `LD_DEBUG=libs`.
- **Dynamic libraries (`ldd`):** `libc.so.6`, `libgcc_s.so.1` only (CUDA `.so` shims: `libc.so.6` only via pure C Driver API).
- **AVX-512 safety:** Strictly unaligned user-buffer loads/stores (`_mm512_loadu_*` / `_mm512_maskz_loadu_epi8`); zero aligned ZMM memory ops on user buffers.

## Benchmarks (Matched Whole-Command Wall Time)

Benchmark fixture: 6 chromosomes (6 Mb total), 300 multi-exon genes (3–6 exons, introns 100–4,000 bp; canonical `GT-AG` 90%, `GC-AG` 7%, `AT-AC` 3%, `+`/`-` strands), 2,000 cDNAs (0.2% noise), 50,000 single-end 150 bp RNA-seq reads (50% junction-spanning, 0.2% noise), and 50,000 paired-end 150 bp pairs (100,000 reads total).

CPU host: AMD EPYC 7452 (AVX2). Baseline: stock GMAP/GSNAP (`2019-09-12`).

```text
Workload                     Threads  v0.2.0   v0.3.0   Stock    vs v0.2.0  vs Stock  RSS v0.3.0 (vs Stock)
---------------------------  -------  -------  -------  -------  ---------  --------  ---------------------
gmap 2k cDNAs (-f samse)     1t       0.48s    0.36s    14.99s   1.33x      41.6x     228 MB (206 MB)
gmap 2k cDNAs (-f samse)     8t       0.27s    0.09s    2.05s    3.00x      22.8x     223 MB (377 MB)
gmap 2k cDNAs (-f samse)     16t      0.26s    0.08s    1.31s    3.25x      16.4x     219 MB (499 MB)
gsnap 50k SE (-A sam -N 1)   1t       2.80s    1.94s    6.11s    1.44x      3.15x     231 MB (191 MB)
gsnap 50k SE (-A sam -N 1)   8t       0.68s    0.44s    1.42s    1.55x      3.23x     229 MB (195 MB)
gsnap 50k SE (-A sam -N 1)   16t      0.53s    0.30s    0.87s    1.77x      2.90x     223 MB (195 MB)
gsnap 50k PE (-A sam -N 1)   1t       5.06s    4.81s    9.64s    1.05x      2.00x     239 MB (191 MB)
gsnap 50k PE (-A sam -N 1)   8t       1.10s    0.81s    1.93s    1.36x      2.38x     245 MB (198 MB)
gsnap 50k PE (-A sam -N 1)   16t      0.77s    0.53s    1.18s    1.45x      2.23x     235 MB (207 MB)
```

`gmap_build` (6 Mb, k=15) produces bit-identical `GMF1` index files to `v0.2.0` (`bfa33feaefe584e5...`).

## Changes in v0.3.0

- **Zero-copy `mmap` hash table loading** (`PROT_READ | MAP_PRIVATE`) for `ht_keys` and `ht_meta` (87% of `GMF1` index size), with unaligned-safe reads and full backwards compatibility with `v0.2.0` `.gmf` indices. Cuts index load latency from `0.19s` to near-zero and speeds up `gmap-fast` 16t by **3.25x** (`0.26s -> 0.08s`).
- **Eliminated redundant spliced alignment pass** in `gsnap-fast`: caches grouped diagonals per strand from pass 1 so overhang rescue executes directly on cached diagonals instead of re-collecting seeds, re-sorting diagonals, and re-running 1-intron/2-intron chaining.
- **Zero-allocation scratch reuse & SAM formatting:** per-thread reusable `GsnapScratch` / `GmapScratch` buffers, direct-to-output CIGAR/SEQ/QUAL formatting (no per-read `String` or `revcomp` allocations), and `16384`-read CPU chunks (`4096` for `gmap`) to reduce thread barrier overhead.
- **O(N) stable 10-bit LSD radix sort** in `gmap_build-fast`, 256-byte LUTs for base canonicalization/revcomp/2-bit encoding, SIMD `count_mismatches` in spliced hit evaluation, integer `leading_zeros` log2 in `gmap` chaining, and fast all-match/all-mismatch branches in AVX2/AVX-512 prefix/suffix match kernels.
- **Strict parity:** `9/9` bit-exact SAM parity vs `v0.2.0` (excluding `@PG` version header line), bit-exact `1t == 8t == 16t` determinism across all workloads, and bit-exact `.gmf` index output.

## Parity & Determinism

- `v0.3.0 == v0.2.0` (excluding `@PG` header line): **9/9 bit-exact** across `gmap`/`gsnap SE`/`gsnap PE` at `1t`, `8t`, `16t`.
- `1t == 8t == 16t`: **bit-exact** across all 3 workloads.
- `GMF1` index (`gmap_build-fast v0.3.0 == v0.2.0`): **bit-exact** (`bfa33feaefe584e5...`).
- `--simd auto == avx2 == scalar`: **bit-exact**.
- Pure CPU default: `0` `libcuda` loads in `LD_DEBUG=libs`, `0` ELF path leaks.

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

## Limitations (v0.3.0)

- Uses a self-contained fast binary index (`<dir>/<db>/<db>.gmf`) built by `gmap_build-fast`; does not read legacy GMAP `.ref153offsets64meta` index files directly.
- `gsnap-fast` novel splicing supports 1-intron (`M-N-M`) and 2-intron (`M-N-M-N-M`) spliced reads plus canonical `8–28 bp` terminal overhang rescue.
- Output formats implemented: `samse`/`sam`, `gff3_gene`, `psl`, and default human-readable path summary.
- Live Xeon AVX-512 runtime execution verified for zero aligned ZMM user-buffer memory ops.

## Build

```bash
# CPU binary (pure std Rust + C11 SIMD dispatch)
cargo build --release --offline

# Unit tests
cargo test --release --offline

# Clippy gate
cargo clippy --all-targets --offline -- -D warnings
```
