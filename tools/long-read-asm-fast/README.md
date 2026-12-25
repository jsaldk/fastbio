# long-read-asm-fast

Clean-room, zero-dependency (`std`-only) MIT-licensed Rust utility providing:

1. **Fast native long-read pre-profiler, filter, and overlap-graph QC** (`profile`, `filter`):
   - Exact read-length statistics: `min`, `max`, `mean`, `median`, `N50`, `L50`, `N90`, `L90`, and `GC%`.
   - Phred+33 base quality distribution (`mean_base_q`, `Q10`/`Q20`/`Q30` read fractions, 5-bin histogram).
   - Homopolymer-compressed (HPC) canonical 2-bit minimizer sketching (`-k`, `-w`) with multiplicity-based coverage peak and genome-size estimation.
   - Deterministic duplicate and low-quality/short-read triage (`keep`, `low_len`, `low_q`, `duplicate`) with filtered FASTQ (`--out-fastq`) and per-read TSV (`--out-tsv`) emission.
   - Repeat-capped overlap-graph QC (`--min-shared`, `--max-bucket`): edge count, union-find connected components, degree classes (`isolated`, `tips`, `internal`, `branching`), and `bubble_risk_frac`.
   - Atomic SHA-256-keyed checkpoint/resume (`--checkpoint`, `--resume`, `--verify-checkpoint`) that fails closed on input or parameter mismatch.
   - Byte-exact determinism across `1t == 8t == 16t` (parallel per-read stage merged in original read order; global aggregations run deterministically).
   - Honest `--device cpu|gpu|auto` reporting: this zero-dep CPU-only build always executes on `cpu` and sets `fallback_used=true` when `gpu` is requested.
2. **Separate Flye and hifiasm pipeline manifest/adapter layers** (`flye-plan`, `hifiasm-plan`):
   - Strictly separate modules (`src/adapters/flye.rs` and `src/adapters/hifiasm.rs`) preserving upstream CLI semantics and license separation.
   - No upstream source code from Flye (BSD-3-Clause) or hifiasm (MIT) is bundled, vendored, or linked. See [NOTICE.md](NOTICE.md).

## Local Tool Availability Status

Inspected read-only in the benchmark environment (`sej` and local biotools root):

```text
Tool            Status                Notes
--------------------------------------------------------------------------------
flye            MISSING (blocker)     Not on PATH or in local biotools
hifiasm         MISSING (blocker)     Not on PATH or in local biotools
fastgz          MISSING (blocker)     Not on PATH or in local biotools
minimap2-fast   AVAILABLE (NFS)       v0.3.0 in local biotools (minimap2-fast)
samtools-fast   AVAILABLE (NFS)       v0.3.0 in local biotools (samtools-fast)
samtools        AVAILABLE (system)    /usr/bin/samtools on sej
```

End-to-end Flye and hifiasm assembly benchmarks remain blocked pending local installation/pinning of exact upstream versions and commit IDs.

## Build, Test, and Audit

```sh
cargo clippy --all-targets --offline -- -D warnings
cargo test --release --offline
cargo build --release --offline
```

For path-clean release binaries, pass `--remap-path-prefix` via `RUSTFLAGS` replacing the local source directory and toolchain root with `/build` and `/rust`.

Verified release binary (`sej`, `rustc 1.94.0`):

- Binary size: `523K` (stripped, `lto = "thin"`, `panic = "abort"`).
- `ldd`: pure system runtime libraries only (`linux-vdso.so.1`, `libgcc_s.so.1`, `libc.so.6`, `ld-linux-x86-64.so.2`).
- Path/host leak scan: `0` ELF hits, `0` source/doc hits.
- Tests: `7/7` integration tests passed in `0.01s`.

## Usage

```text
long-read-asm-fast profile [OPTIONS] <reads.fastq|reads.fasta>
long-read-asm-fast filter  [OPTIONS] <reads.fastq|reads.fasta> --out-fastq <out.fastq>
long-read-asm-fast flye-plan <flye-args...>
long-read-asm-fast hifiasm-plan <hifiasm-args...>
```

Run `--help` for all options.

## Synthetic Benchmark

Measured on `sej` (256-core host, load `88.54 101.53 65.58`), 3 repeats per point, `k=15`, `w=10`, reproducing with `scripts/bench_synthetic.py`:

```text
Fixture   Reads    Mbp  Threads  Median(s)       Range(s)   Mbp/s    N50/N90  PeakCov   EstGenBp   Edges  SHA12
----------------------------------------------------------------------------------------------------------------------
HiFi      5,000  19.97        1     1.4566  1.4514-1.4583    13.7  4020/3609       38    525,500  198,896  e521c9b8d2d0
HiFi      5,000  19.97        8     0.9308  0.9235-0.9464    21.5  4020/3609       38    525,500  198,896  e521c9b8d2d0
HiFi      5,000  19.97       16     0.9302  0.9245-0.9457    21.5  4020/3609       38    525,500  198,896  e521c9b8d2d0
ONT       5,000  19.93        1     1.7645  1.7563-1.7805    11.3  4104/3240        2  9,964,806  202,235  c04772fda32e
ONT       5,000  19.93        8     1.2459  1.2357-1.2650    16.0  4104/3240        2  9,964,806  202,235  c04772fda32e
ONT       5,000  19.93       16     1.1940  1.1854-1.2034    16.7  4104/3240        2  9,964,806  202,235  c04772fda32e
```

Peak RSS (HiFi): `110,412 KiB` (`1t`), `106,312 KiB` (`8t`), `88,012 KiB` (`16t`).

- **Exactness:** `N50`, `L50`, `N90`, and `L90` match the independent Python reference exactly on both fixtures.
- **Determinism:** `1t == 8t == 16t` normalized JSON SHA-256 is byte-identical on both fixtures.
- **Honest limitations:**
  - Only the per-read HPC minimizer extraction/GC/Q-hist stage is multi-threaded; the global inverted index and overlap edge sweep are currently single-threaded, which caps scaling at ~1.57x (`HiFi`) / ~1.48x (`ONT`) on 20 Mbp.
  - On the noisy synthetic ONT fixture (`3.0%` substitution/indel error with `k=15` HPC), the naive multiplicity mode (`cov >= 2`) picks the error-kmer shoulder at coverage `2` instead of the true genome peak. Adding valley-finding before peak selection is the next accuracy improvement.

## License

MIT License. See [LICENSE](LICENSE).
