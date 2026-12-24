# cdbfasta-fast

> **Original Tool:** CDBFASTA / CDBYANK (v0.99 / v0.981)
> **Original Authors & Citation:**
> - Geo Pertea et al., The Institute for Genomic Research (TIGR) / Center for Computational Biology, Johns Hopkins University — *CDBFASTA / CDBYANK* (fast indexing and retrieval of multi-FASTA and FASTQ records).
> - Underlying Constant Database (`cdb`) format specification: D. J. Bernstein (1996), *cdb — Constant Database*.
> - **Upstream License:** Artistic License (original C++ implementation); `cdbfasta-fast` is a 100% clean-room MIT-licensed native implementation.
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite the original tool!*

`cdbfasta-fast` is a clean-room, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional runtime-`dlopen` dual CUDA 13/12) drop-in acceleration of **`cdbfasta`** and **`cdbyank`**. It produces **100.00% bit-exact, stock-compatible `.cidx` index files** with full bidirectional interoperability (stock `cdbyank` reads `cdbfasta-fast` `.cidx` files and `cdbyank-fast` reads stock `cdbfasta` `.cidx` files) and delivers up to **40.6x faster multi-key (`-m`) indexing**, **12.0x faster SwissProt FASTA indexing**, **6.7x faster 2M-read FASTQ (`-Q`) indexing**, and **3.5x faster 200k-key batch retrieval**.

Default `--device cpu` opens **zero** CUDA/NVIDIA shared libraries (`0 MiB` VRAM). Opt-in `--device gpu` / `--gpu 1` / `--device auto` loads `libcdbfasta_fast_cuda.so` (CUDA 13) or `libcdbfasta_fast_cuda_cu12.so` (CUDA 12) dynamically via `dlopen` for GPU-accelerated bulk record scanning, hashing, and batch CDB table probing.

---

## Performance Benchmarks (Before -> After)

Measured head-to-head against unmodified CDBFASTA v0.99 / CDBYANK v0.981 on real SwissProt (575,748 proteins, 254 MB) and 2,000,000-read FASTQ (647 MB) datasets. Note that `cdbfasta-fast` uses zero-copy `mmap`, so reported host RSS includes the mapped read-only file pages rather than anonymous heap allocations.

### `cdbfasta` Indexing Benchmarks

```text
Dataset                               Mode                Speedup  Wall Time (Before -> After)  Peak RAM / VRAM (Before -> After)        Parity
------------------------------------  ------------------  -------  ---------------------------  ---------------------------------------  ---------------
SwissProt 575k (254 MB, default)      CPU 1t (AVX2)          3.7x  1.68s -> 0.46s               12.0 MiB -> 297 MiB / 0 MiB VRAM         100% bit-exact
SwissProt 575k (254 MB, default)      CPU 16t (AVX2)        12.0x  1.68s -> 0.14s               12.0 MiB -> 285 MiB / 0 MiB VRAM         100% bit-exact
SwissProt 575k (254 MB, default)      GPU RTX A5000 CU13     3.0x  1.68s -> 0.56s               12.0 MiB -> 460 MiB / 340 MiB VRAM       100% bit-exact
SwissProt 575k (254 MB, default)      GPU RTX A5000 CU12     3.0x  1.68s -> 0.56s               12.0 MiB -> 460 MiB / 340 MiB VRAM       100% bit-exact
SwissProt 575k (254 MB, default)      GPU L40 CU13           2.5x  1.68s -> 0.68s               12.0 MiB -> 455 MiB / n/r VRAM           100% bit-exact
SwissProt 575k (254 MB, default)      GPU L40 CU12           2.5x  1.68s -> 0.66s               12.0 MiB -> 455 MiB / n/r VRAM           100% bit-exact
SwissProt 575k (254 MB, -m 3.0M keys) CPU 16t (AVX2)        40.6x  21.13s -> 0.52s              51.0 MiB -> 489 MiB / 0 MiB VRAM         100% bit-exact
SwissProt 575k (254 MB, -c shortcut)  CPU 16t (AVX2)         8.4x  1.35s -> 0.16s               12.0 MiB -> 279 MiB / 0 MiB VRAM         100% bit-exact
SwissProt 575k (254 MB, -i case-ins)  CPU 16t (AVX2)         7.0x  1.75s -> 0.25s               19.0 MiB -> 333 MiB / 0 MiB VRAM         100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         CPU 1t (AVX2)          1.4x  3.36s -> 2.44s               32.0 MiB -> 796 MiB / 0 MiB VRAM         100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         CPU 16t (AVX2)         6.7x  3.36s -> 0.50s               32.0 MiB -> 827 MiB / 0 MiB VRAM         100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         GPU L40 CU12           3.6x  3.36s -> 0.94s               32.0 MiB -> 977 MiB / n/r VRAM           100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         GPU L40 CU13           3.5x  3.36s -> 0.96s               32.0 MiB -> 976 MiB / n/r VRAM           100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         GPU RTX A5000 CU12     3.3x  3.36s -> 1.01s               32.0 MiB -> 980 MiB / n/r VRAM           100% bit-exact
FASTQ 2.0M reads (647 MB, -Q)         GPU RTX A5000 CU13     3.3x  3.36s -> 1.02s               32.0 MiB -> 980 MiB / n/r VRAM           100% bit-exact
```

### `cdbyank` Batch Retrieval & Index Inspection Benchmarks

```text
Dataset                               Mode                Speedup  Wall Time (Before -> After)  Peak RAM / VRAM (Before -> After)        Parity
------------------------------------  ------------------  -------  ---------------------------  ---------------------------------------  ---------------
SwissProt 575k (-l list all keys)     CPU 1t (AVX2)          3.0x  0.09s -> 0.03s               3.0 MiB -> 25.0 MiB / 0 MiB VRAM         100% byte-exact
SwissProt 50k batch keys (stdin)      CPU 1t (AVX2)          1.7x  0.17s -> 0.10s               31.0 MiB -> 280 MiB / 0 MiB VRAM         100% byte-exact
SwissProt 50k batch keys (stdin)      CPU 16t (AVX2)         2.1x  0.17s -> 0.08s               31.0 MiB -> 276 MiB / 0 MiB VRAM         100% byte-exact
SwissProt 200k batch keys (stdin)     CPU 1t (AVX2)          2.4x  0.66s -> 0.27s               31.0 MiB -> 292 MiB / 0 MiB VRAM         100% byte-exact
SwissProt 200k batch keys (stdin)     CPU 16t (AVX2)         3.5x  0.66s -> 0.19s               31.0 MiB -> 288 MiB / 0 MiB VRAM         100% byte-exact
SwissProt 200k batch keys (stdin)     GPU RTX A5000 CU13     1.4x  0.66s -> 0.47s               31.0 MiB -> 457 MiB / 248 MiB VRAM       100% byte-exact
SwissProt 200k batch keys (stdin)     GPU RTX A5000 CU12     1.3x  0.66s -> 0.52s               31.0 MiB -> 457 MiB / 248 MiB VRAM       100% byte-exact
SwissProt 200k batch keys (stdin)     GPU L40 CU13           1.1x  0.66s -> 0.62s               31.0 MiB -> 454 MiB / n/r VRAM           100% byte-exact
SwissProt 200k batch keys (stdin)     GPU L40 CU12           1.0x  0.66s -> 0.69s               31.0 MiB -> 454 MiB / n/r VRAM           100% byte-exact
FASTQ 2.0M 100k batch keys (stdin)    CPU 1t (AVX2)          1.5x  0.40s -> 0.26s               97.0 MiB -> 725 MiB / 0 MiB VRAM         100% byte-exact
FASTQ 2.0M 100k batch keys (stdin)    CPU 16t (AVX2)         2.5x  0.40s -> 0.16s               97.0 MiB -> 717 MiB / 0 MiB VRAM         100% byte-exact
FASTQ 2.0M 100k batch keys (stdin)    GPU RTX A5000 CU13     1.0x  0.40s -> 0.42s               97.0 MiB -> 889 MiB / n/r VRAM           100% byte-exact
```

*Why CPU 16t beats GPU on single-shot runs:* indexing and yanking a 254–647 MB file is PCIe/file-I/O bound; CUDA context initialization (~0.18–0.30s) plus PCIe transfer dominates sub-second workloads, whereas 16-core SIMD scanning + `O(N)` path-compressed DSU hash-table construction completes in 0.14–0.52s directly on host RAM with zero VRAM usage. Opt-in `--device gpu` delivers 100% bit-exact parity across both CUDA 13 and CUDA 12.

---

## Drop-In Usage

Use the provided wrappers (`wrappers/cdbfasta`, `wrappers/cdbyank`) or invoke `cdbfasta-fast` via symlink (`argv[0]` dispatch) or `--program cdbfasta|cdbyank`. All standard CDBFASTA / CDBYANK options work unchanged:

```bash
# Index a multi-FASTA file (16 CPU threads, stock-compatible .cidx)
cdbfasta proteins.faa -o proteins.faa.cidx -t 16

# Multi-key (-m), NCBI shortcut (-c/-C/-a/-A), case-insensitive (-i), FASTQ (-Q), custom delimiter (-r)
cdbfasta proteins.faa -m -t 16
cdbfasta proteins.faa -c -i -t 16
cdbfasta reads.fastq -Q -t 16
cdbfasta records.txt -r "##" -t 16

# Retrieve a single key, duplicate keys (-x), defline only (-F), byte offset (-P), range (-R)
cdbyank proteins.faa.cidx -a sp|P12345|PROT_HUMAN
cdbyank proteins.faa.cidx -a dup_key -x
cdbyank proteins.faa.cidx -a sp|P12345|PROT_HUMAN -F
cdbyank proteins.faa.cidx -a "sp|P12345|PROT_HUMAN 10 80" -R

# High-throughput batch retrieval from stdin (exiting non-zero if any key is missing via -E)
cdbyank proteins.faa.cidx -t 16 -E -o subset.faa < keys.txt

# Index statistics and key listing
cdbyank proteins.faa.cidx -n
cdbyank proteins.faa.cidx -s
cdbyank proteins.faa.cidx -l > all_keys.txt

# Optional GPU execution (dlopen CUDA 13 or CUDA 12)
cdbfasta proteins.faa --device gpu -t 16
cdbyank proteins.faa.cidx --device gpu -o subset.faa < keys.txt
```

### Extra Acceleration Flags

- `-t, --threads <N>` — worker thread count (defaults to min(CPU cores, 16)).
- `--device cpu|gpu|auto` — compute backend (default: `cpu`; never opens CUDA libraries).
- `--gpu 0|1` — shorthand for `--device cpu` / `--device gpu`.
- `--simd auto|avx512|avx2|scalar` — override runtime C11 SIMD dispatch.
- `-E` (`cdbyank`) — exit non-zero if any requested key is not found.

---

## Architecture Highlights

- **Single-pass C11 SIMD scanner (`csrc/`):** runtime CPUID + XGETBV dispatch across AVX-512 (64 bytes/iter using unaligned loads only), AVX2 (32 bytes/iter), and portable scalar fallback for `\n<delim>` FASTA framing, `\n` FASTQ framing, byte lookup, and ASCII lowercasing.
- **`O(N)` path-compressed DSU CDB hash-table builder (`src/cdb.rs`):** open-addressed linear probing on duplicate-heavy multi-key indexes (`-m`, where common words like `"protein"` occur >200,000 times) degrades to `O(N^2)` in naive builders. `cdbfasta-fast` uses per-bucket path-compressed next-free-slot DSU across all 256 buckets in parallel, producing bit-for-bit identical linear-probe placement in `O(N)` time (**40.6x faster** than stock on SwissProt `-m`).
- **Dual CUDA 13 / CUDA 12 `dlopen` backend (`cuda/`, `src/gpu.rs`):** self-contained CUDA kernels for bulk FASTA/FASTQ record scanning, key extraction, DJB hashing, and single-launch batch CDB hash-table probing (single-hit and `-x` multi-hit). Compiled with `-cudart static` so shared libraries depend only on `libc`.

---

## Building from Source

```bash
# Build native CPU binary (Rust std-only + C11 SIMD; zero external crates)
cargo build --release
cargo test --release

# Optional: build dual CUDA 13 and CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT License — see [LICENSE](LICENSE).
