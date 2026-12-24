# blastfmt-fast

> **Original Tools:** NCBI BLAST+ 2.9.0 `convert2blastmask` and `blast_formatter`
> **Original Authors:** Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (NCBI / NLM / NIH)
> **Paper:** [BLAST+: architecture and applications (BMC Bioinformatics, 2009)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-10-421)
> **Upstream License:** Public Domain (US Government Work)
>
> This clean-room MIT implementation is provided purely for convenience and runtime speed. All scientific credit belongs to the original NCBI BLAST+ authors. Please cite their paper.

`blastfmt-fast` v0.2.0 is a zero-dependency, std-only Rust + C11 SIMD (AVX-512/AVX2/scalar) + optional dual CUDA 13/12 drop-in replacement for NCBI BLAST+ `convert2blastmask` and `blast_formatter`.

## Features

- Multi-call binary dispatching by `argv[0]` basename (`convert2blastmask`, `blast_formatter`) or `--program convert2blastmask|blast_formatter`.
- `convert2blastmask`: zero-copy `mmap`, single-pass FASTA record indexing, cached CPUID feature dispatch, vectorized lowercase run-length detection (`_mm512_loadu_si512` / `_mm256_loadu_si256` / scalar), zero-allocation Seq-id parsing and ASN.1 formatting, bounded-wave parallel output for `interval`, `maskinfo_asn1_text`, `maskinfo_asn1_bin`, `maskinfo_xml`, and `fasta` (`-in_format fasta|interval`, `-parse_seqids`, `-masking_algorithm dust|seg|windowmasker|repeat|other`).
- `blast_formatter`: zero-copy multi-archive `Blast4-archive` ASN.1 text parser (`-outfmt 11`), minimal read-only BLAST v4 database reader with range-sliced sequence decoding, O(1) BLOSUM62 lookup table, direct-to-buffer tabular formatting, supporting `outfmt 0`, `6` (custom columns + `delim=`), `7`, `10`, and `11`.
- Optional dual CUDA 13/12 runtime `dlopen` shims (`libblastfmt_fast_cuda.so` and `libblastfmt_fast_cuda_cu12.so`, `libc.so.6` only) with automatic CPU fallback when no GPU is visible.
- Local-only safety: `-rid` fails closed cleanly with an informative error recommending `-archive`.

## What Changed in v0.2.0

- Fixed ASN.1 BER `Seq-id` context tags for `swissprot` (`[7]`, `0xA7`) and `other`/`ref` (`[9]`, `0xA9`) in both `convert2blastmask` and `blastdb_read`, achieving 100.00% byte-exact parity on SwissProt `maskinfo_asn1_bin`.
- Cached `bf_simd_detect()` via relaxed atomic load/store so per-sequence calls no longer re-execute `CPUID`/`XGETBV`.
- Eliminated redundant second `>` scan in FASTA indexing, per-sequence `Vec<&str>` allocations in `parse_seq_id`, and temporary `Vec<u8>` allocations in `packed-int` ASN.1 text formatting.
- Switched parallel `convert2blastmask` output to bounded waves (2.1x lower peak RSS on 146 MB XML output) with batched XML tag literals and fast-path escaping.
- Added fast-path span copying and non-allocating `skip_string()` in the ASN.1 lexer, direct-to-buffer tabular formatting, skipped sequence buffer allocation when not requested, and an O(1) BLOSUM62 table in `blast_formatter`.
- Fixed all compiler and clippy warnings (`cargo clippy --all-targets -- -D warnings`: 0 warnings, 0 errors).

## Performance and Parity

Measured against stock NCBI BLAST+ 2.9.0+ on identical inputs (CPU 16t, median of 3 runs, `-out /dev/null` for pure compute/format timing; byte-exact parity verified on real output files):

| Tool | Dataset | Stock | v0.1.0 | v0.2.0 | Speedup vs Stock | Peak RSS (v0.1.0 → v0.2.0) | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| `convert2blastmask` | Soft-masked DNA 50 Mbp (`interval`) | 0.53 s | 0.02 s | 0.02 s | 26.5x | 51 → 52 MiB | 100.00% byte-exact |
| `convert2blastmask` | Soft-masked DNA 50 Mbp (`maskinfo_asn1_text`) | 0.60 s | 0.02 s | 0.02 s | 30.0x | 50 → 51 MiB | 100.00% byte-exact |
| `convert2blastmask` | Soft-masked DNA 50 Mbp (`maskinfo_asn1_bin`) | 0.59 s | 0.02 s | 0.02 s | 29.5x | 50 → 51 MiB | 100.00% byte-exact |
| `convert2blastmask` | Soft-masked DNA 50 Mbp (`maskinfo_xml`) | 0.64 s | 0.03 s | 0.03 s | 21.3x | 68 → 70 MiB | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`maskinfo_asn1_text`) | 1.61 s | 0.11 s | 0.03 s | 53.7x | 66 → 68 MiB | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`maskinfo_asn1_bin`) | 1.61 s | 0.10 s | 0.03 s | 53.7x | 50 → 51 MiB | 100.00% byte-exact (fixed `[7]`) |
| `convert2blastmask` | SwissProt 100k (`maskinfo_xml`) | 1.85 s | 0.13 s | 0.07 s | 26.4x | 176 → 84 MiB | 100.00% byte-exact |
| `blast_formatter` | `blastp` 200 queries (`outfmt 6`) | 0.31 s | 0.03 s | 0.02 s | 15.5x | 9 → 9 MiB | 100.00% byte-exact |
| `blast_formatter` | `blastp` 200 queries (`outfmt 7`) | 0.32 s | 0.03 s | 0.02 s | 16.0x | 9 → 9 MiB | 100.00% byte-exact |
| `blast_formatter` | `blastp` 200 queries (`outfmt 10`) | 0.31 s | 0.03 s | 0.02 s | 15.5x | 9 → 9 MiB | 100.00% byte-exact |

Note: For `convert2blastmask`, host CPU SIMD scanning is memory-bandwidth bound and faster than PCIe transfer to a GPU on 100–250 MB FASTA files; `--device cpu` is the default, while `--device gpu` is provided for CUDA-accelerated bulk pipelines.

## Usage

```sh
# Soft-masked FASTA to BLAST maskinfo ASN.1 text (drop-in)
convert2blastmask -in masked.fa -out mask.asn \
  -outfmt maskinfo_asn1_text -masking_algorithm dust -masking_options "level=20; window=64; linker=1"

# Reformat BLAST+ -outfmt 11 archive to tabular (drop-in)
blast_formatter -archive results.asn -outfmt 6 -out hits.tsv

# Custom columns and delimiter
blast_formatter -archive results.asn -outfmt "6 delim=, qaccver saccver length qstart qend sstart send sstrand" -out hits.csv

# Direct multi-call invocation with FastBio flags
blastfmt-fast --program convert2blastmask --simd auto -t 16 -in masked.fa -out mask.bin \
  -outfmt maskinfo_asn1_bin -masking_algorithm dust -masking_options "level=20"
```

## Build

```sh
cargo build --release
cargo test --release
# Optional dual CUDA 13/12 shims:
./scripts/build_cuda.sh dist/lib /usr/local/cuda-13 /usr/local/cuda-12
```

## License

MIT License. See [LICENSE](LICENSE).
