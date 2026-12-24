# canu-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512/AVX2/scalar + optional dual CUDA 13/12 native drop-in replacement for the core **Canu v1.4** local long-read assembly pipeline (`useGrid=false`).

## Original Tool & Credit

- **Original Tool:** Canu v1.4 (`canu` — Koren et al., *Genome Research* 2017, doi:10.1101/gr.215087.116)
- **Upstream License:** GPL-2.0 / public domain (NCBI/NHGRI)
- **This Implementation:** Clean-room MIT rewrite (`zero` upstream Canu C++/Java/Perl code copied; zero external Rust crates).

This native implementation is provided purely for runtime speed and zero-dependency portability — all scientific credit belongs to the original Canu authors. Please cite their paper.

## Architecture

- **Zero external crates (`Cargo.toml` `[dependencies]` empty).** Dynamic link table (`ldd`): `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` only.
- **Runtime-dispatched C11 SIMD (`--simd auto|avx512|avx2|scalar`):**
  - Strictly unaligned AVX-512 loads/stores (`_mm512_loadu_*` / `_mm512_storeu_*`; verified zero aligned ZMM memory ops on user buffers).
  - Vectorized ASCII-to-2-bit encoding, reverse complement, sorted `uint64` MinHash sketch intersection, and exact byte match counting.
- **Optional dual CUDA 13 / CUDA 12 plugin (`--device cuda`, default `--device cpu`):**
  - `libcanu_fast_cuda.so` (CUDA 13.2: `sm_75,80,86,89,90,120` + `compute_120` PTX).
  - `libcanu_fast_cuda_cu12.so` (CUDA 12.8: `sm_75,80,86,89,90` + `compute_90` PTX).
  - Dynamically loaded via `dlopen` only when `--device cuda` is requested (`0 MiB` VRAM and `0` `libcuda` hits in default `--device cpu` mode).
  - GPU-accelerated all-vs-all bottom-256 MinHash overlap discovery (`k_minhash_all_pairs`) and batched diagonal seed-chaining kernel (`k_batch_diag_chain`).
- **End-to-end stages:**
  1. `correct`: 2-pass canonical `(k, w)`-minimizer overlap discovery + banded Needleman-Wunsch anchored consensus with exact homopolymer/tandem-repeat left-alignment normalization, read-end extension, and deterministic `BTreeMap` majority insertion voting -> `<prefix>.correctedReads.fasta.gz`
  2. `trim`: overlap-based trimming (OBT) -> `<prefix>.trimmedReads.fasta.gz`
  3. `assemble`: containment removal + bidirected string graph + Myers transitive reduction + tip pruning + unitig compaction + 1-pass read-to-contig polishing + deterministic redundant-contig pruning (`>= 90%` k-mer duplication) -> `<prefix>.unitigs.fasta`, `<prefix>.contigs.fasta`, `<prefix>.gfa` (GFA1)

## Benchmarks vs Stock Canu v1.4

Matched synthetic 500 kb bacterial genome (2 planted 1.8 kb repeats), 25x coverage, 5–10 kb read lengths.

```text
Mode                        Fixture  Threads  Wall Time          Speedup  Peak RSS / VRAM Delta   Contigs  Total bp   N50 bp    k21 Prec  k21 Rec  Est Err
--------------------------  -------  -------  -----------------  -------  ----------------------  -------  ---------  --------  --------  -------  -------
Stock Canu v1.4 (CPU, J8)   pb500k   8t       283.17s *          1.0x     2,056 MiB / 0 MiB       n/r *    n/r *      n/r *     n/r *     n/r *    n/r *
canu-fast v0.1.0 (avx2)     pb500k   8t       283.17s -> 14.50s  19.5x    456 MiB / 0 MiB         12       587,659    159,607   0.7240    0.7630   1.526%
canu-fast v0.2.0 (avx2)     pb500k   8t       283.17s -> 18.79s  15.1x    457 MiB / 0 MiB         5        509,952    160,253   0.99974   0.99773  0.001%
canu-fast v0.2.0 (avx2)     pb500k   16t      283.17s -> 12.22s  23.2x    457 MiB / 0 MiB         5        509,952    160,253   0.99974   0.99773  0.001%
canu-fast v0.1.0 (avx2)     ont500k  8t       13.77s             n/a      419 MiB / 0 MiB         13       592,680    142,837   0.513     0.563    3.13%
canu-fast v0.2.0 (avx2)     ont500k  8t       20.31s             n/a      420 MiB / 0 MiB         5        523,914    186,403   0.99229   0.99259  0.037%
canu-fast v0.1.0 (CUDA)     pb500k   8t       283.17s -> 56.23s  5.0x     516 MiB / ~207 MiB      12       587,659    159,607   0.724     0.763    1.53%
  correct-overlap stage     pb500k   8t       3.16s -> 2.39s     1.33x    ~207 MiB (35,581 cands) --       --         --        --        --       --
```

`*` Stock Canu v1.4 required `java=/usr/lib/jvm/java-8-openjdk-amd64/bin/java` (OpenJDK 11 dropped `-d64`), completed correction, trimming, and `bogart` unitigging, then exited 1 at final `gkStore_clone` on CephFS symlinks after 283.17s. Corrected-read 21-mer comparison on `pb500k`: raw `0.0418` prec / `0.9500` rec, stock Canu v1.4 `0.8733` prec / `0.9999` rec, `canu-fast v0.1.0` `0.2382` prec / `1.0000` rec, **`canu-fast v0.2.0` `0.94319` prec / `1.00000` rec (`0.278%` est. error)**.

## Parity & Portability

- **SHA-256 bit-exact parity** on `pb500k` across `--simd auto`, `--simd avx2`, `--simd scalar`, `8t`, and `16t`:
  - `pb500k.contigs.fasta`: `f4a3aab837050ec7d074f349780eccab2550577557115f05a4e6a716feb3aca7`
  - `pb500k.correctedReads.fasta.gz`: `c6aef4debf10f0584a830bd8197114e1e381cf27fa968e95097c9d9b2c3929a0`
- **CPU vs CUDA plugin:** CUDA `.so` libs (`libcanu_fast_cuda.so`, `libcanu_fast_cuda_cu12.so`) are unchanged from v0.1.0 and continue to accelerate MinHash overlap candidate discovery when `--device cuda` is requested.
- **Zero-`libcuda` default CPU mode** verified via `LD_DEBUG=libs` (`libcuda_hits=0`).
- **Zero aligned ZMM memory ops on user buffers** verified via `objdump -d` (`vmovdqa64` only on `%rip`-relative `.rodata` constants).
- **Zero internal hostname/path leaks** verified via `strings` (`leak_hits=0`).
- **Unit tests:** `cargo test --release` passes 5/5 (CLI, genomeSize parsing, SIMD parity, gzip trailer, tiny assembly roundtrip).

## Usage

```bash
canu-fast -p sample -d out_dir genomeSize=500k \
  useGrid=false maxThreads=8 stopOnReadQuality=false \
  -pacbio-raw reads.fasta

# Opt-in CUDA MinHash overlap discovery
canu-fast -p sample -d out_dir genomeSize=500k \
  useGrid=false maxThreads=8 stopOnReadQuality=false \
  --device cuda \
  -pacbio-raw reads.fasta
```

Supported flags: `-correct`, `-trim`, `-assemble`, `-trim-assemble`, `-p`, `-d`, `-s`, `genomeSize=`, `useGrid=false`, `maxThreads=`, `stopOnReadQuality=false`, `minReadLength=`, `minOverlapLength=`, `corOutCoverage=`, `errorRate=`, `-pacbio-raw`, `-pacbio-corrected`, `-nanopore-raw`, `-nanopore-corrected`, `--simd {auto,avx512,avx2,scalar}`, `--device {cpu,cuda}`, `--no-gzip`, `-version`, `-help`.

## Build

```bash
cargo build --release
cargo test --release
bash scripts/build_cuda.sh dist/lib   # optional dual CUDA 13/12 plugin build
```

## Limitations (v0.2.0)

- GPU mode accelerates only the MinHash overlap candidate discovery stage; consensus correction, polishing, and string-graph assembly remain on CPU.
- Local-only (`useGrid=false`); grid submission is not implemented.
