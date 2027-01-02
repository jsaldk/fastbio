# Native Blood and Rust command comparisons

[Run 52138041931](https://github.com/jsaldk/fastbio/actions/runs/52138041931) · [Raw paired results](results.json) · [Manual workflow](../../.github/workflows/blood-commands.yml)

These isolated executables implement six operations. Each parses its inputs and writes the final file format. None forwards requests to another executable or links the production implementation. The stock executable is the unmodified FastBio release build. The Rust alternative is a backport of the Blood algorithms. The installed binaries and defaults are unchanged.

## Measurements

All 144 timed three-way comparisons matched on exit status, stdout, stderr, output file names and file contents. The DUST check also matched 5,126 generated regression records, excluded below. Times include process startup and I/O. Ratios above 1 favor the candidate.

| Command and input | Blood | Rust port |
|---|---:|---:|
| DUST · 150 | 1.245× | 1.559× |
| DUST · 9 | 1.054× | 1.094× |
| WindowMasker · 150 | 0.658× | 0.738× |
| WindowMasker · 9 | 0.989× | 1.010× |
| KaijuP MEM · 50 queries | 1.042× | 1.145× |
| KaijuP MEM · self-search | 1.035× | 1.173× |
| SNAP index · 150 | 1.362× | 2.171× |
| SNAP index · 9 | 1.258× | 1.369× |
| Kaiju DNA index · 150 | 0.288× | 0.340× |
| Kaiju DNA index · 9 | 0.808× | 0.877× |
| SGA preprocess · 150 | 0.986× | 0.942× |
| SGA preprocess · 9 | 1.029× | 1.012× |

DUST and SNAP indexing each beat stock in 24/24 pairs per candidate. For DUST, a suffix exceeding the default score must contain five occurrences of some triplet. Keeping the last four positions of each triplet lets the scanner reject windows before evaluating all suffixes. On the 150-record file the [earlier exhaustive scan](https://github.com/jsaldk/fastbio/actions/runs/52137578915) was slower than stock. The machines differ across runs. Compare variants within each job.

The files are small. The 150-record sample has 150,381 bases and 11 DUST intervals. Both maskers produced only the nine headers on the smaller file. KaijuP uses the first 50 protein fragments as the dictionary and the remaining 50 as queries, yielding 5 hits. The second test uses all 100 records as both dictionary and queries, yielding 100 hits. This tests matching semantics and file handling. It does not measure scientific accuracy or establish sustained throughput.

## Replay

From the repository root on Linux x86-64-v3 with Blood 0.0.24, Clang 18, Rust and Python 3.10+ installed, use a fresh working directory for outputs. The example builds the candidates once. Change the tool variable for each stock build.

~~~sh
set -eu
root="$PWD"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
export BLOOD_BIN="$tmp/standalone" BACKPORT="$tmp/port"
cd "$root/experiments/blood-commands"
(cd native && blood test && blood build --release -o "$BLOOD_BIN")
rustc --edition 2021 -O backport.rs -o "$BACKPORT"

for tool in blastmask windowmasker sga snap kaiju
do
  (cd "$root/tools/$tool-fast" && cargo build --release --bin "$tool-fast")
  export STOCK="$root/tools/$tool-fast/target/release/$tool-fast"
  python3 bench.py "$tool"
  python3 bench.py "$tool" "$root/tools/mafft-fast/crates/mafft-core/tests/fixtures/iupac_16s_9.fa"
  if [ "$tool" = kaiju ]; then python3 bench.py kaijup; fi
  if [ "$tool" = blastmask ]; then python3 verify.py; fi
done
~~~

For another FASTA file, set the three executable paths and run `python3 bench.py TOOL /path/to/input.fa`. For a protein query and dictionary use `python3 bench.py kaijup /path/to/query.fa /path/to/dictionary.fa` with the Kaiju stock binary. The harness stages shared inputs once, including stock WindowMasker ASCII counts or a stock Kaiju protein index where needed. Neither setup step is timed. The three timed commands read the same files. The harness pins one allowed CPU, runs one warmup, then repeats the six execution orders twice. It fails on the first mismatch. Samples are nanoseconds. Speeds are medians of paired stock time divided by candidate time. Binary hashes use stock, Blood, Rust order. Output hashes follow each row's outputs list.

## Input and command boundaries

Both candidates take a selector before the stock arguments shown below. Use them only with trusted, well-formed data in a disposable directory. Named outputs may replace existing files.

- `blastmask --program dustmasker -in INPUT -out FILE -t 1` runs the default nucleotide interval mode. The window is 64 and the level is 20. Protein masking and alternate thresholds are excluded.
- `windowmasker -ustat HIST -in INPUT -out FILE -t 1` uses default interval output with the stock ASCII histogram and unit length 1–12. Both masking commands also support stdout by omitting `-out FILE`.
- `kaiju kaijup -a mem -f DB -i INPUT -z 1 -o FILE` uses an existing 20-letter protein FMI, FASTA, default minimum 11 and nonverbose output. The port builds symbol-position lists, walks terminator chains and searches tied exact matches. It omits taxonomy, greedy scoring and translation.
- `kaiju mkbwt -n 1 -a DNA -o index INPUT` constructs the DNA BWT and sampled suffix array using stable rank doubling. It writes `index.bwt` and `index.sa`. The protein search uses a separate prebuilt dictionary.
- `snap index INPUT . -t 1 --simd scalar` writes `snap_fast.idx` using sorted packed keys, seed length 20 and a 24-bit position. The reference including padding must fit in 16,777,216 bases. This measures indexing only.
- `sga preprocess INPUT` filters a single FASTA file and emits FASTA on stdout. [Overlap is a separate comparison](https://github.com/jsaldk/fastbio/pull/70).

The inputs are [dna150.fa](../../tools/cdhit-fast/tests/data/dna150.fa), [iupac_16s_9.fa](../../tools/mafft-fast/crates/mafft-core/tests/fixtures/iupac_16s_9.fa) and [hemo100.fa](../../tools/clustalo-fast/tests/data/hemo100.fa). The harness records content hashes. Candidates read whole files into memory. Other command lines, malformed inputs, memory limits, large indexes, multithreading and accelerators remain unqualified.
