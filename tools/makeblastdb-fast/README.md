# makeblastdb-fast

> **Original Tool:** NCBI BLAST+ (`makeblastdb` & `blastdbcmd`, v2.9.0+)
> **Original Authors & Citation:**
> - Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, and Thomas L. Madden (2009), *"BLAST+: architecture and applications"*, *BMC Bioinformatics* 10:421. https://doi.org/10.1186/1471-2105-10-421
> - **Upstream License:** Public Domain (NCBI C++ Toolkit); `makeblastdb-fast` is a 100% clean-room MIT-licensed native implementation.
>
> *This clean-room MIT-licensed native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors. Please cite their paper!*

`makeblastdb-fast` is a clean-room, zero-dependency (`std`-only Rust + C11 AVX-512/AVX2/scalar SIMD + optional runtime-`dlopen` dual CUDA 13/12) drop-in acceleration of **`makeblastdb`** and **`blastdbcmd`**. It builds **100% stock-compatible NCBI BLASTDB v4 databases** (`.pin`/`.phr`/`.psq`, `.nin`/`.nhr`/`.nsq`, `-parse_seqids` ISAM `.psi`/`.psd`/`.nsi`/`.nsd`/`.pni`/`.pnd`/`.pog`/`.nog`, and `-hash_index` `.phi`/`.phd`/`.nhi`/`.nhd`) that pass stock `blastdbcheck -full` (`rc = 0`) and yield **100.00% byte-exact (`diff = 0`)** search output under stock `blastp` and `blastn`. Its `blastdbcmd` engine reads both BLASTDB v4 and v5 databases cleanly with **100.00% byte-exact** retrieval output.

Default `--device cpu` opens **zero** CUDA/NVIDIA shared libraries (`0 MiB` VRAM). Opt-in `--device gpu` / `--gpu 1` / `--device auto` loads `libmakeblastdb_fast_cuda.so` (CUDA 13) or `libmakeblastdb_fast_cuda_cu12.so` (CUDA 12) dynamically via `dlopen` for GPU-accelerated bulk sequence encoding and decoding.

---

## Performance Benchmarks (Before -> After)

Measured head-to-head against unmodified NCBI BLAST+ 2.9.0 `makeblastdb` and `blastdbcmd` on SwissProt (575,748 proteins, 254 MB), a 111.3 Mbp multi-genome metagenome, and *Aspergillus oryzae* RIB40 chromosomes (37.9 Mbp with N-ambiguity gaps). Because `makeblastdb-fast` memory-maps inputs (`mmap`), reported host RSS includes read-only mapped file pages.

### `makeblastdb` Database Construction Benchmarks

```text
Dataset                               Mode                Speedup  Wall Time (Before -> After)  Peak RAM / VRAM (Before -> After)          Parity
------------------------------------  ------------------  -------  ---------------------------  -----------------------------------------  ------------------------
SwissProt 575k (254 MB, default)      CPU 1t (AVX2)          9.0x  11.04s -> 1.23s              14.7 MiB -> 467 MiB / 0 MiB VRAM           100% bit-exact (.phr/.psq)
SwissProt 575k (254 MB, default)      CPU 16t (AVX2)        17.5x  11.04s -> 0.63s              14.7 MiB -> 496 MiB / 0 MiB VRAM           100% bit-exact (.phr/.psq)
SwissProt 575k (254 MB, default)      GPU RTX A5000 CU12    10.9x  11.04s -> 1.01s              14.7 MiB -> 690 MiB / 670 MiB VRAM         100% bit-exact vs CPU
SwissProt 575k (254 MB, default)      GPU RTX A5000 CU13     6.0x  11.04s -> 1.83s              14.7 MiB -> 693 MiB / 670 MiB VRAM         100% bit-exact vs CPU
SwissProt 575k (254 MB, default)      GPU L40 CU13           8.5x  11.04s -> 1.30s              14.7 MiB -> 689 MiB / 892 MiB VRAM         100% bit-exact vs CPU
SwissProt 575k (254 MB, default)      GPU L40 CU12           8.4x  11.04s -> 1.32s              14.7 MiB -> 690 MiB / 892 MiB VRAM         100% bit-exact vs CPU
SwissProt 575k (-parse_seqids)        CPU 1t (AVX2)          8.5x  16.49s -> 1.95s              199 MiB -> 541 MiB / 0 MiB VRAM            100% bit-exact (all files)
SwissProt 575k (-parse_seqids)        CPU 16t (AVX2)        14.5x  16.49s -> 1.14s              199 MiB -> 600 MiB / 0 MiB VRAM            100% bit-exact (all files)
SwissProt 575k (-parse_seqids)        GPU RTX A5000 CU12     9.7x  16.49s -> 1.70s              199 MiB -> 793 MiB / 670 MiB VRAM          100% bit-exact vs CPU
SwissProt 575k (-parse_seqids)        GPU RTX A5000 CU13     9.6x  16.49s -> 1.72s              199 MiB -> 793 MiB / 670 MiB VRAM          100% bit-exact vs CPU
SwissProt 575k (-parse_seqids)        GPU L40 CU12           9.1x  16.49s -> 1.82s              199 MiB -> 788 MiB / 892 MiB VRAM          100% bit-exact vs CPU
SwissProt 575k (-parse_seqids)        GPU L40 CU13           8.9x  16.49s -> 1.86s              199 MiB -> 790 MiB / 892 MiB VRAM          100% bit-exact vs CPU
Metagenome 111.3 Mbp (default)        CPU 1t (AVX2)          2.9x  0.99s -> 0.34s               18.7 MiB -> 137 MiB / 0 MiB VRAM           blastdbcheck rc=0; blastn diff=0
Metagenome 111.3 Mbp (default)        CPU 16t (AVX2)         8.3x  0.99s -> 0.12s               18.7 MiB -> 116 MiB / 0 MiB VRAM           blastdbcheck rc=0; blastn diff=0
Metagenome 111.3 Mbp (default)        GPU RTX A5000 CU12     1.9x  0.99s -> 0.53s               18.7 MiB -> 407 MiB / n/r VRAM             100% bit-exact vs CPU
Metagenome 111.3 Mbp (default)        GPU L40 CU12           1.2x  0.99s -> 0.82s               18.7 MiB -> 402 MiB / n/r VRAM             100% bit-exact vs CPU
Metagenome 111.3 Mbp (-parse_seqids)  CPU 16t (AVX2)         9.0x  0.99s -> 0.11s               18.7 MiB -> 116 MiB / 0 MiB VRAM           blastdbcheck rc=0; blastn diff=0
A. oryzae 37.9 Mbp (N-gaps, default)  CPU 1t (AVX2)          2.6x  0.45s -> 0.17s               36.7 MiB -> 53.0 MiB / 0 MiB VRAM          blastdbcheck rc=0; blastn diff=0
A. oryzae 37.9 Mbp (N-gaps, default)  CPU 16t (AVX2)        11.3x  0.45s -> 0.04s               36.7 MiB -> 75.0 MiB / 0 MiB VRAM          blastdbcheck rc=0; blastn diff=0
A. oryzae 37.9 Mbp (N-gaps, default)  GPU RTX A5000 CU12     1.1x  0.45s -> 0.42s               36.7 MiB -> 249 MiB / n/r VRAM             100% bit-exact vs CPU
A. oryzae 37.9 Mbp (N-gaps, -parse)   CPU 16t (AVX2)         9.2x  0.46s -> 0.05s               36.7 MiB -> 77.0 MiB / 0 MiB VRAM          blastdbcheck rc=0; blastn diff=0
```

### `blastdbcmd` Retrieval & Extraction Benchmarks

```text
Dataset                               Mode                Speedup  Wall Time (Before -> After)  Peak RAM / VRAM (Before -> After)          Parity
------------------------------------  ------------------  -------  ---------------------------  -----------------------------------------  ------------------------
SwissProt 575k (-entry all)           CPU 1t (AVX2)          5.5x  9.93s -> 1.81s               287 MiB -> 300 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 575k (-entry all)           CPU 16t (AVX2)        24.2x  9.93s -> 0.41s               287 MiB -> 313 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 575k (-entry all)           GPU RTX A5000 CU13     8.3x  9.93s -> 1.20s               287 MiB -> 761 MiB / n/r VRAM              100% byte-exact vs CPU
SwissProt 575k (-entry all)           GPU L40 CU12           7.2x  9.93s -> 1.37s               287 MiB -> 759 MiB / n/r VRAM              100% byte-exact vs CPU
SwissProt 50k (-entry_batch)          CPU 1t (AVX2)          6.7x  1.41s -> 0.21s               294 MiB -> 277 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 50k (-entry_batch)          CPU 16t (AVX2)        20.1x  1.41s -> 0.07s               294 MiB -> 295 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 200k (-entry_batch)         CPU 1t (AVX2)          8.2x  5.34s -> 0.65s               232 MiB -> 211 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 200k (-entry_batch)         CPU 16t (AVX2)        31.4x  5.34s -> 0.17s               232 MiB -> 225 MiB / 0 MiB VRAM            100% byte-exact
SwissProt 200k (-entry_batch)         GPU RTX A5000 CU13     5.2x  5.34s -> 1.02s               232 MiB -> 663 MiB / n/r VRAM              100% byte-exact vs CPU
SwissProt 200k (-entry_batch)         GPU L40 CU12           4.9x  5.34s -> 1.09s               232 MiB -> 661 MiB / n/r VRAM              100% byte-exact vs CPU
Metagenome 111.3 Mbp (-entry all)     CPU 1t (AVX2)          1.6x  0.31s -> 0.20s               38.2 MiB -> 138 MiB / 0 MiB VRAM           100% byte-exact
Metagenome 111.3 Mbp (-entry all)     CPU 16t (AVX2)         2.4x  0.31s -> 0.13s               38.2 MiB -> 140 MiB / 0 MiB VRAM           100% byte-exact
A. oryzae 37.9 Mbp (-entry all)       CPU 1t (AVX2)          2.3x  0.16s -> 0.07s               25.6 MiB -> 52.0 MiB / 0 MiB VRAM          100% byte-exact
A. oryzae 37.9 Mbp (-entry all)       CPU 16t (AVX2)         3.2x  0.16s -> 0.05s               25.6 MiB -> 65.3 MiB / 0 MiB VRAM          100% byte-exact
```

*Why CPU 16t is fastest for sub-second single-shot DB builds:* CUDA runtime initialization (~0.25–0.40s) plus PCIe transfer dominates workloads under 1 second, whereas 16-core SIMD encoding and parallel radix-sorted ISAM construction complete directly on host RAM with zero VRAM usage. Opt-in `--device gpu` delivers 100% bit-exact parity across both CUDA 13 and CUDA 12.

---

## Drop-In Usage

Use the provided wrappers (`wrappers/makeblastdb`, `wrappers/blastdbcmd`) or invoke `makeblastdb-fast` via symlink (`argv[0]` dispatch) or `--program makeblastdb|blastdbcmd`:

```bash
# Build protein BLAST database (supports plain FASTA, .gz, or '-' stdin)
makeblastdb -in uniprot_sprot.fasta -dbtype prot -out sprot_db -title "SwissProt" -parse_seqids -t 16

# Build nucleotide BLAST database with sequence hash index and taxonomy ID
makeblastdb -in genome.fna.gz -dbtype nucl -out genome_db -parse_seqids -hash_index -taxid 5062 -t 16

# Inspect database metadata (reads both BLASTDB v4 and v5)
blastdbcmd -db sprot_db -info

# Extract all sequences or 200k accessions in parallel
blastdbcmd -db sprot_db -entry all -t 16 -out all.faa
blastdbcmd -db sprot_db -entry_batch accessions.txt -t 16 -out subset.faa

# Extract nucleotide subrange on minus strand with custom format
blastdbcmd -db genome_db -entry chr1 -range 1000-5000 -strand minus -outfmt "%a\t%l\t%s"

# Optional GPU execution (dlopen CUDA 13 or CUDA 12)
makeblastdb -in uniprot_sprot.fasta -dbtype prot -out sprot_db --device gpu -t 16
blastdbcmd -db sprot_db -entry all --device gpu -t 16 -out all.faa
```

### Extra Acceleration Flags

- `-t, --threads <N>` — worker thread count (default: `min(cores, 16)`).
- `--device cpu|gpu|auto` — compute backend (default: `cpu`; never opens CUDA libraries).
- `--gpu 0|1` — shorthand for `--device cpu` / `--device gpu`.
- `--simd auto|avx512|avx2|scalar` — override runtime C11 SIMD dispatch.
- `--date <str>` — pin a deterministic BLASTDB date string (also honors `SOURCE_DATE_EPOCH`).

---

## Architecture Highlights

- **Single-pass C11 SIMD encoder/decoder (`csrc/`):** runtime CPUID + XGETBV dispatch across AVX-512 (64 bytes/iter, strictly unaligned loads/stores — zero aligned `zmm` memory operations), AVX2 (32 bytes/iter), and portable scalar fallback for `\n>` FASTA framing, fused whitespace-stripping + NCBISTDAA protein encoding, pure-ACGT 2-bit DNA packing, NCBI4NA encoding, NCBISTDAA/2NA decoding, and IUPAC reverse complementation.
- **Native `std`-only RFC 1952/1951 `.gz` reader (`src/gzip.rs`):** transparent `.fasta.gz` input with zero `libz` link dependency.
- **Exact BLASTDB v4 BER ASN.1 & ISAM engines (`src/asn1.rs`, `src/isam.rs`):** clean-room BER encoder/decoder for `Blast-def-line-set` (supporting `sp|`, `tr|`, `ref|`, `gb|`, `emb|`, `dbj|`, `tpg|`, `tpe|`, `tpd|`, `pir|`, `prf|`, `gi|`, `gnl|`, `lcl|`, `pdb|`, and Ctrl-A redundant deflines) plus 256-way parallel radix-sorted String ISAM (`.psi`/`.psd`, `.nsi`/`.nsd`), Hash ISAM (`.phi`/`.phd`, `.nhi`/`.nhd`), Numeric GI ISAM (`.pni`/`.pnd`, `.nni`/`.nnd`), and OID-to-GI maps (`.pog`/`.nog`).
- **Dual CUDA 13 / CUDA 12 `dlopen` backend (`cuda/`, `src/gpu.rs`):** self-contained CUDA kernels for bulk protein NCBISTDAA encoding, tiled parallel nucleotide 4NA/2NA encoding, and bulk sequence decoding. Compiled with `-cudart static` so shared libraries link only `libc`.

---

## Building from Source

```bash
# Build native CPU binary (Rust std-only + C11 SIMD; zero external crates)
cargo build --release
cargo test --release

# Build optional dual CUDA 13 + CUDA 12 shared libraries
./scripts/build_cuda.sh ./lib /usr/local/cuda-13 /usr/local/cuda-12
```

---

## License

MIT License. See [LICENSE](LICENSE).
