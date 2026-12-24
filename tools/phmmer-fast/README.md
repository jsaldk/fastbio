# phmmer-fast

Clean-room MIT-licensed pure-`std` Rust (zero external crates) + C11 runtime-dispatched AVX-512 / AVX2 / scalar + opt-in dual CUDA 13/12 native drop-in replacement for the remaining HMMER 3.4 suite:

- `phmmer` — protein sequence(s) vs protein FASTA database (single-sequence BLOSUM62 Plan-7 Farrar-striped register-resident MSV + fixed-point int32 local Viterbi, `--tblout`, `--domtblout`)
- `nhmmscan` — dual-strand (`+`/`-`) DNA/RNA sequence(s) vs `.hmm` profile database (`--tblout`)
- `hmmfetch` — `--index <hmmfile>` + fast indexed fetch by name/accession or `-f <keyfile>` (100% byte-exact)
- `hmmstat` — HMMER 3.4 profile summary statistics (`idx name accession nseq eff_nseq M relent compKL`)
- `makehmmerdb` — fast binary DNA database builder

## Design

- **Zero external Rust crates**: pure Rust `std` only.
- **Portable runtime-dispatched C11 SIMD**: baseline x86-64 binary dispatches register-resident Farrar striped AVX-512 (`Q = 1..8`, `_mm512_loadu_*` / `_mm512_storeu_*` only, zero aligned ZMM memory ops), AVX2 (`Q = 1..10`), or scalar via cached CPUID/XGETBV.
- **CPU-only default**: `--device cpu` uses 0 MiB VRAM and performs zero `libcuda` dynamic loads.
- **Opt-in dual CUDA 13/12 driver-API plugins**: `libphmmer_fast_cuda.so` (`sm_75..120` + `compute_120` PTX) and `libphmmer_fast_cuda_cu12.so` (`sm_75..90` + `compute_90` PTX) are loaded via `dlopen("libcuda.so.1")` only when `--device gpu` or `--device cuda` is passed. Both link against `libc.so.6` only.
- **Deterministic bit-exactness**: exact ungapped saturating `uint8_t` striped MSV (width-invariant across `W = 1, 32, 64` and CUDA) and fixed-point `int32_t` local Viterbi with deterministic sorting guarantee identical SHA-256 outputs across `--simd {auto,avx512,avx2,scalar}`, `1t == 16t`, and CPU vs GPU.

## Usage

```bash
phmmer-fast phmmer --cpu 16 --tblout out.tbl queries.fa db.fa
phmmer-fast phmmer --device gpu --tblout out.tbl queries.fa db.fa
phmmer-fast nhmmscan --cpu 16 --tblout out.tbl profiles.hmm dna_queries.fa
phmmer-fast hmmfetch --index profiles.hmm
phmmer-fast hmmfetch -f profiles.hmm keys.txt > subset.hmm
phmmer-fast hmmstat profiles.hmm
phmmer-fast makehmmerdb dna_db.fa dna_db.hdb
```

Wrappers in `wrappers/{phmmer,nhmmscan,hmmfetch,hmmstat,makehmmerdb}` forward directly to the multi-call binary with unmodified CLI flags (`--cpu`, `-E`, `--domE`, `--tblout`, `--domtblout`, `-o`, `--noali`, `--max`, `-f`, `--index`, `--dna`, `--rna`, `--amino`, `-h`, plus `--device {cpu,gpu,cuda}` and `--simd {auto,avx512,avx2,scalar}`).

## Build

```bash
cargo test
cargo build --release
# Optional dual CUDA 13/12 driver-API plugins:
./scripts/build_cuda.sh dist/lib build_cuda_tmp
```

## Benchmarks (v0.2.0, matched fixtures)

Hardware: CPU benchmarks on 128-core x86-64 AVX2 server; GPU benchmarks on NVIDIA RTX A5000 (24 GiB). Whole-command wall time including startup, IO, and host-device transfers.

| Tool | Workload | Stock 1t | Stock 16t | Fast 1t | Fast 16t | Fast GPU | Parity / Exactness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `phmmer` | 25 q x 6k AA DB | 0.906 s | 0.771 s | 0.194 s (4.66x) | 0.072 s (10.77x vs 16t, 12.65x vs 1t) | 1.026 s (0.34x vs fast 1t on GPU node) | recall=1.000, r=0.99817, SHA-256 1t==16t==scalar==avx2==gpu |
| `nhmmscan` | 60 DNA q x 60 HMMs | 0.148 s | 0.315 s | 0.043 s (3.47x) | 0.018 s (17.11x vs 16t, 8.01x vs 1t) | 0.768 s (0.07x vs fast 1t on GPU node) | recall=1.000, r=0.99788, SHA-256 1t==16t==scalar==gpu |
| `hmmfetch --index` | 600 HMMs | 0.212 s | - | 0.024 s (9.00x) | - | - | creates indexed offset table |
| `hmmfetch -f` | 100 keys / 600 HMMs | 0.074 s | - | 0.005 s (13.64x) | - | - | 100% byte-exact SHA-256 vs stock |
| `hmmstat` | 600 HMMs | 0.177 s | - | 0.080 s (2.22x) | - | - | 600/600 exact meta, max relent diff 0.000 |
| `makehmmerdb` | 260 DNA seqs | 0.091 s | - | 0.005 s (17.14x) | - | - | 44.6 KB vs 109.0 KB binary DB |

### Known Limitations (v0.2.0)

- GPU mode is slower than the upgraded register-resident striped CPU path on these small fixtures (`25x6k` and `60x60`) due to CUDA context init and per-query kernel launch overhead; GPU mode is retained for large-DB batch scans and verified bit-exact vs CPU.
- `phmmer` and `nhmmscan` emit summary tables (`--tblout`/`--domtblout`) without full ASCII pairwise alignments.
- `phmmer` / `nhmmscan` report higher decoy counts at default `-E 10.0` than stock HMMER because full `null2` composition bias correction is not yet enabled (recall is 1.0000 and bit-score Pearson `r > 0.997` on shared hits).
- `makehmmerdb` writes a clean-room 4-bit packed binary format (`PFHDB001`), not stock HMMER's suffix-array format.

## License

MIT — see [LICENSE](LICENSE).
