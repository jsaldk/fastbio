# blastfmt-fast

> **Original Tools:** NCBI BLAST+ 2.9.0 `convert2blastmask` and `blast_formatter`
> **Original Authors:** Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (NCBI / NLM / NIH)
> **Paper:** [BLAST+: architecture and applications (BMC Bioinformatics, 2009)](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-10-421)
> **Upstream License:** Public Domain (US Government Work)
>
> This clean-room MIT implementation is provided purely for convenience and runtime speed. All scientific credit belongs to the original NCBI BLAST+ authors. Please cite their paper.

`blastfmt-fast` is a zero-dependency, std-only Rust + C11 SIMD (AVX-512/AVX2/scalar) + optional dual CUDA 13/12 drop-in replacement for NCBI BLAST+ `convert2blastmask` and `blast_formatter`.

## Features

- Multi-call binary dispatching by `argv[0]` basename (`convert2blastmask`, `blast_formatter`) or `--program convert2blastmask|blast_formatter`.
- `convert2blastmask`: zero-copy `mmap`, vectorized lowercase run-length detection (`_mm512_loadu_si512` / `_mm256_loadu_si256` / scalar), parallel order-preserving formatting for `interval`, `maskinfo_asn1_text`, `maskinfo_asn1_bin`, `maskinfo_xml`, and `fasta` (`-in_format fasta|interval`, `-parse_seqids`, `-masking_algorithm dust|seg|windowmasker|repeat|other`).
- `blast_formatter`: zero-copy multi-archive `Blast4-archive` ASN.1 text parser (`-outfmt 11`), minimal read-only BLAST v4 database reader with range-sliced sequence decoding, supporting `outfmt 0`, `6` (custom columns + `delim=`), `7`, `10`, and `11`.
- Optional dual CUDA 13/12 runtime `dlopen` shims (`libblastfmt_fast_cuda.so` and `libblastfmt_fast_cuda_cu12.so`, `libc.so.6` only) with automatic CPU fallback when no GPU is visible.
- Local-only safety: `-rid` fails closed cleanly with an informative error recommending `-archive`.

## Performance and Parity

Measured against stock NCBI BLAST+ 2.9.0 on identical inputs:

| Tool | Dataset | Mode | Stock | blastfmt-fast | Speedup | Parity |
|---|---|---|---:|---:|---:|---|
| `convert2blastmask` | Metagenome 111.3 Mbp (`interval`) | CPU 16t | 1.18 s | 0.04 s | 29.5x | 100.00% byte-exact |
| `convert2blastmask` | Metagenome 111.3 Mbp (`maskinfo_asn1_text`) | CPU 16t | 1.41 s | 0.13 s | 10.8x | 100.00% byte-exact |
| `convert2blastmask` | Metagenome 111.3 Mbp (`maskinfo_asn1_bin`) | CPU 16t | 1.23 s | 0.07 s | 17.6x | 100.00% byte-exact |
| `convert2blastmask` | Metagenome 111.3 Mbp (`maskinfo_xml`) | CPU 16t | 2.10 s | 0.68 s | 3.1x | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`maskinfo_asn1_text`) | CPU 16t | 1.59 s | 0.11 s | 14.5x | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`maskinfo_asn1_bin`) | CPU 16t | 1.55 s | 0.10 s | 15.5x | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`interval`) | CPU 16t | 1.25 s | 0.11 s | 11.4x | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 100k (`maskinfo_xml`) | CPU 16t | 1.82 s | 0.19 s | 9.6x | 100.00% byte-exact |
| `convert2blastmask` | SwissProt 575k (`maskinfo_asn1_text`) | CPU 16t | exception | 0.65 s | n/a | 1t == 16t == GPU bit-exact |
| `convert2blastmask` | Metagenome 111.3 Mbp (`maskinfo_asn1_text`) | GPU L40 / A5000 (CU13 & CU12) | 1.41 s | 2.19–4.38 s | 0.3–0.6x | 100.00% bit-exact |
| `blast_formatter` | `blastp` 200 queries (`outfmt 6/7/10`) | CPU 16t | 0.25–0.30 s | 0.05–0.09 s | 3.3–5.0x | 100.00% byte-exact |
| `blast_formatter` | `blastn` 10 queries (`outfmt 6/7/10`) | CPU 16t | 0.02–0.06 s | 0.00–0.07 s | up to >6x | 100.00% byte-exact |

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
