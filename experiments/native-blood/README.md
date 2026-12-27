# Native Blood trials

[Full commands](results/run1.json) · [Second run](results/run2.json) · [Standalone repeat](results/run3.json)

Try [Blood](https://github.com/anomalyco/blood/tree/v0.0.24) for a complete operation or for a loop over a large buffer. Keep the existing executable as the control. Run both against the same inputs and report complete command times separately from isolated measurements. Keep new implementations opt-in until they meet the command's exactness, speed and resource targets on representative inputs.

## Ten release commands

**480 of 480 timed pairs matched. No command reached 1.10×** when Rust called a native Blood library for each integer. The median of the ten tool medians was 0.956×. A value above 1 means Blood was faster.

| Command | Speed | Wins |
|---|---:|---:|
| bowtie2 | 0.954× | 2/48 |
| blastmask | 1.008× | 37/48 |
| trimmomatic | 0.751× | 0/48 |
| windowmasker | 0.979× | 5/48 |
| gffread | 0.958× | 0/48 |
| ufasta | 0.783× | 0/48 |
| sga | 0.969× | 0/48 |
| mummer | 0.912× | 0/48 |
| kaiju | 0.982× | 0/48 |
| snap | 0.873× | 0/48 |

These are mixed Rust and Blood builds. Each uses the production command with exactly one formatter replaced in scratch. The library call includes a checked 20-byte buffer, a trap check and a copy. An untimed probe must reach that exact symbol. This measures the cost of the full integration, including loading a 76,648-byte shared library. These timings cannot isolate the cause of the slowdown.

### Selection and methods

- Start from [262b2dc](https://github.com/jsaldk/fastbio/tree/262b2dca8e17850554d390925573c661264e8fc5). Rank unique tools by the smaller mixed-input speedup of the packed **Rust port** in [screen 1](https://github.com/jsaldk/fastbio/blob/fa6858af8d247ffbd3fe503e3afca200f78c34e2/experiments/blood/decimal/results.json) and [screen 2](https://github.com/jsaldk/fastbio/blob/fa6858af8d247ffbd3fe503e3afca200f78c34e2/experiments/blood/decimal/repeat.json). Keep the best site per tool. The [manifest](top10.json) pins the ten selected sites and scores. This ranks formatter opportunities, independent of tool popularity.
- Each [synthetic workload](fixtures.py) runs on one logical CPU. Two seeds × two jobs × 12 alternating pairs per tool, excluding build, setup, warm-up and output validation. The two seeds vary inputs within one workload shape. The first run recorded one distinct stderr hash per workload. The repeat also enforces that check. Both require success, exact stdout and all listed files. All 20 output hash sets reproduced across runs.
- Report median paired stock time divided by candidate time. Keep all samples. Hosted runner CPUs vary between jobs. The JSON includes hardware, versions, binary sizes for the mixed builds, hashes and individual timings in nanoseconds.

## Standalone Blood

### File sizes and offsets

The [Blood program](sizes/main.blood) implements the single-file, single-threaded `ufasta sizes -i` operation. It maps the file, scans line boundaries and formats the complete output. It includes a single-line fast path. The comparisons include startup, parsing and stdout. It accepts a file path only and implements no other ufasta modes.

Both runs matched stock Rust and the [optional Rust port in #56](https://github.com/jsaldk/fastbio/pull/56) on 128 edge cases and every timed execution. Blood won 95/96 comparisons with stock Rust. Medium records were the clearest improvement over both controls. Numbers in each cell are Intel Xeon 6975P-C / AMD EPYC 9V74, with 12 balanced orders on each CPU.

| Records | vs stock | vs #56 |
|---|---:|---:|
| short | 1.175× / 1.453× | 1.006× / 1.111× |
| medium | 1.204× / 1.210× | 1.100× / 1.110× |
| wrapped | 1.043× / 1.087× | 0.981× / 1.003× |
| long | 1.050× / 1.094× | 1.052× / 1.076× |

Timing differences include the choice of scanning algorithm and allocation strategy. The program reserves half the input length for output, which could be expensive for large files. Peak RAM, other hosts, unsupported CLI modes and representative production files still need testing before adoption.

### Integer batches

The standalone [Blood loop](batch/main.blood) consumes a buffer of 262,144 little-endian unsigned values and writes newline-separated decimal output. Each [Rust control](control.rs) uses one exact stock helper. Each process must match Python's output, including boundary values. Two warm-ups precede 12 alternating pairs per distribution. The same Blood executable is reused for every helper.

On the mixed distribution, all ten comparisons favored Blood on both hosts. Inner-loop speedups spanned 1.41–1.83× and whole-process speedups spanned 1.12–1.33× including pipes and startup. These are isolated batches. The ten full commands above still cross the language boundary for every field.

## Reproduce

Linux x86-64-v3, Blood 0.0.24, Clang 18, Rust/Cargo, a C compiler and Python 3.10+ are needed. Start in this directory. The scripts build in temporary directories. Cargo may resolve dependencies for tools without a lockfile. The [manual workflow](../../.github/workflows/native-blood.yml) pins and verifies the Blood archive.

```sh
export BLOOD_TOOLCHAIN=local BLOOD_CPU=x86-64-v3 BLOOD_CLANG=clang-18
python3 -B test_runner.py
for tool in bowtie2 blastmask trimmomatic windowmasker gffread ufasta sga mummer kaiju snap
do
  python3 run.py "$tool" || exit 1
done
python3 batch.py
python3 sizes.py
```

For the third arm, run `python3 sizes.py --packed /path/to/checkout` with a separate checkout at [94c892b](https://github.com/jsaldk/fastbio/tree/94c892b05030081758675853a1fde265c4715126). The recorded jobs are [run 1](https://github.com/jsaldk/fastbio/actions/runs/52096470170), [run 2](https://github.com/jsaldk/fastbio/actions/runs/52096862527) and [run 3](https://github.com/jsaldk/fastbio/actions/runs/52097052299).
