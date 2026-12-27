# Unsigned decimal formatting across FastBio

This offline experiment compares 14 isolated Rust append functions from 13 tools at [262b2dc](https://github.com/jsaldk/fastbio/tree/262b2dca8e17850554d390925573c661264e8fc5). It extends the [ufasta experiment](../ufasta/README.md) with the same two-digit Rust control and Rust adaptation of Blood 0.0.24's eight-digit formatter. No compiler for Blood is needed here.

## Results

**13 of 14 helpers in 12 of 13 tools passed** on an AMD EPYC 9V74, logical CPU 4. All implementations matched every byte of the reference. On mixed values the packed formatter ran 1.52–2.06× as fast as the originals and 1.24–1.44× as fast as the two-digit control. The original Mash helper already handles single-digit values directly. Its packed alternative scored only 0.41× on that case, so it was excluded.

A [second run](repeat.json) reproduced the same 13 selections. The mixed range was 1.50–2.02×, and Mash scored 0.44× for single digits. Both runs generated identical diffs. The table shows the first run.

The first two columns of ratios compare each alternative to its original on mixed values. The last column isolates the single-digit stress case for the packed formatter. The [raw results](results.json) retain every distribution and timing.

| Helper | Packed | Pair | Single |
|---|---:|---:|---:|
| blastmask | 1.95× | 1.46× | 1.22× |
| bowtie1 | 1.57× | 1.18× | 1.35× |
| bowtie2 | 2.06× | 1.65× | 1.12× |
| gffread | 1.97× | 1.44× | 1.36× |
| kaiju | 1.87× | 1.36× | 1.54× |
| makeblastdb | 1.80× | 1.37× | 1.34× |
| mash | 1.52× | 1.18× | 0.41× |
| mummer | 1.73× | 1.38× | 1.41× |
| sga | 1.73× | 1.33× | 1.45× |
| snap | 1.75× | 1.36× | 1.48× |
| trimmomatic | 1.96× | 1.61× | 1.39× |
| ufasta | 1.73× | 1.34× | 1.53× |
| windowmasker counts | 1.93× | 1.47× | 1.25× |
| windowmasker format | 1.92× | 1.49× | 1.35× |

## Reproduce

Run from this directory on x86-64-v3 Linux with Python 3.10+, Git, taskset and rustc. Replace CPU 4 with an allowed core. The supplied sample used rustc 1.101.0, optimizations enabled and overflow checks on.

```sh
python3 -B test_screen.py
tmp=$(mktemp -d)
python3 -B run.py /path/to/fastbio "$tmp/run" --cpu 4 --patch
```

The runner reads only the function names and paths in [helpers.json](helpers.json). Each SHA-256 covers the exact source bytes from the inline attribute through the closing brace, including the signature. Changed, missing or ambiguous definitions abort the run. The script compiles an isolated temporary harness and writes a new results directory outside the checkout. The optional unified diff includes only helpers that pass on the current run. It preserves argument order and visibility and adds the upstream [MIT license](../ufasta/BLOOD-LICENSE.txt) once per affected crate. The script runs `git apply --check` and never applies the patch. Treat this as a separate experiment from the standalone ufasta patch, since both can touch the same function.

## Interpretation

Each case formats 262,144 integers in a preallocated vector with tab separators. Two warm-ups per variant compare the entire buffer, including a prefix, with independent Rust `Display` output. The timer covers the batch loop and appends. It excludes data generation, allocation, verification and I/O. All three builds share a common Rust harness, with dispatch outside the loop.

* Single and short values are drawn from 0–9 and 0–99 respectively. Long samples the full unsigned range of the original type. Edge cycles through zero, the largest two values and neighbors of powers of two and ten.
* Mixed takes equal shares from 0–99, 0–99,999, 0–99,999,999 and the full type range. These are synthetic inputs, with the same deterministic stream across helpers.
* The runner shuffles all three variants within each of 21 rounds. The samples in [results.json](results.json) give the order (0 original, 1 pair table, 2 packed), then all three elapsed times in nanoseconds in fixed variant order. Ratios above 1 favor the candidate. Medians use within-round ratios. Q1 is the lower quartile of the paired original-to-packed ratios.
* The patch requires a mixed median of at least 1.05× over the original, mixed Q1 above 1, a mixed median above 1 against the pair table, and at least 0.95× over the original on every distribution. These are screening thresholds. No significance testing is implied.

Some sources have identical bodies. The compiler can fold equivalent functions, and shared-host scheduling can move timings. These helper results are correlated. They do not measure throughput for whole tools or establish which formatters dominate real workloads.
