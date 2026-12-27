# Standalone record commands in Blood and Rust

[Raw timings](results.json) · [Initial run](https://github.com/jsaldk/fastbio/actions/runs/52136021409) · [Repeat with alternate inputs](https://github.com/jsaldk/fastbio/actions/runs/52136192037)

These are separate, native command profiles. Each reads the input file, applies the operation and emits its own output. No FFI, calls to another tool or precomputed output. The Rust ports use only the standard library. The default CLI and installer are unchanged.

## Measurements

162 matched three-way rounds across 6 different files. All are small upstream public samples. Median command times were only a few milliseconds, so startup costs influence these results. Values above 1 are faster than the unmodified FastBio command.

| Program and trial | Blood | Rust port |
|---|---:|---:|
| mummer first | 1.562× | 1.092× |
| trimmomatic first | 1.101× | 1.057× |
| gffread first | 1.081× | 0.943× |
| mummer repeat | 1.490× | 1.156× |
| mummer second input | 1.077× | 1.020× |
| trimmomatic repeat | 1.099× | 1.058× |
| trimmomatic second input | 1.134× | 1.055× |
| gffread repeat | 1.069× | 0.943× |
| gffread second input | 1.020× | 1.020× |

The strongest repeat was MUMmer on the 166,766-byte Drosophila sample. The corresponding unfiltered command retained all records. The second input exercised both filters. The second Trimmomatic sample retained 810 of 846 records. No broad throughput gain or production parity is established.

## Tested scope

- **Trimmomatic** supports uncompressed four-line single-end FASTQ, one explicit thread, explicit Phred encoding, a trim log and a minimum length. It keeps whole records or emits the dropped entry in the log. It does not implement paired reads, adapters, quality trimming or compression. Blood rounds the two percentage diagnostics with integer ties-to-even. Extreme counts and rounding boundaries need separate validation.
- **GFFread** normalizes GTF with quoted transcript and gene attributes. It groups by transcript ID, orders segments, synthesizes missing exons from CDS, sorts transcripts and writes GTF. Other annotation dialects, GFF3 input, sequence extraction and cuffcompare remain out of scope.
- **MUMmer** supports the delta-filter command on NUCMER or PROMER text, preserving record order and removing empty records. It handles integer length and identity thresholds. It does not implement LIS, uniqueness filters or the rest of the suite.

All three assume well-formed, seekable local inputs and distinct output paths. Each reads the full file into memory. Unsupported arguments or malformed data may terminate differently from stock. Keep these out of production until complete compatibility, memory usage and large real workloads have been checked.

## Reproduce

Run from this directory on Linux x86-64-v3 with Blood 0.0.24, Clang 18, Rust/Cargo and Python 3.10+. Use a disposable output directory when invoking the standalone commands directly. Each package builds with `blood build --release -o /path/to/executable` from its own directory. Each backport builds with `rustc --edition=2021 -O -C overflow-checks=yes backport.rs`.

```sh
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
python3 compare.py trimmomatic sample.fastq --extra other.fastq
python3 compare.py gffread sample.gtf --extra other.gtf
python3 compare.py mummer sample.delta --extra other.delta
```

The runner copies the stock crate into scratch, compiles all three programs and checks every exit code, stdout, stderr and output file byte for byte. It uses one logical CPU and all six orders repeated three times. Reported speedups are medians of stock time divided by candidate time in the same round. File creation and process startup are timed. Compilation, fixture setup and result validation are excluded. The optional second input changes the minimum length from 1 to 90 for FASTQ, enables `-l 3000 -i 96` on delta and retains `-T` for GTF.

## Public inputs

The [manual workflow](../../.github/workflows/blood-records.yml) verifies every download by SHA-256. The data remain at their original sources.

- [Infinidat/slimfastq · tstc.fq](https://github.com/Infinidat/slimfastq/blob/c6ed6697e61cd63da37bfcabc90d53bd054e080c/samples/tstc.fq)
- [openvax/gtfparse · B16.stringtie.head.gtf](https://github.com/openvax/gtfparse/blob/ee9fb532937cbe0abd85780da286756373d08135/tests/data/B16.stringtie.head.gtf)
- [mschatz/galaxy-tools · sample.delta](https://github.com/mschatz/galaxy-tools/blob/0712d559e067748017e1d3b90e8e80e15c901975/tools/assemblytics/test-data/sample.delta)
- [DangJem/ggchord · arabidopsis-first-pair.delta](https://github.com/DangJem/ggchord/blob/672488d47059da1bb9997193b58a3c39f7e3aac9/examples/genome-alignments/arabidopsis-first-pair.delta)
- [gpertea/gffread · transcripts.gtf](https://github.com/gpertea/gffread/blob/05462cdb2bb6025f72a8d93c4797b24155962340/examples/transcripts.gtf)
- [ctglab/isoworm · SRR14510134_fastq_1_clean.fq](https://github.com/ctglab/isoworm/blob/bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/SRR14510134/SRR14510134_fastq_1_clean.fq)
