# Windowed assembly on a real protein sample

[Input revision](https://github.com/soedinglab/MMseqs2/blob/8cc5ce367b5638c4306c2d7cfc652dd099a4643f/examples/DB.fasta) · [Raw timings and memory probes](window-runs.json) · [Runner](qualify.py)

The 512 KiB window reached **676 KiB** observed RSS across the two
main runs. Whole-file #63 reached **12,224 KiB** and the 256 KiB read
build reached **416 KiB**. All 2,712 timed outputs matched stock through EOF.
Both bounded variants also passed every case under RLIMIT_AS of 999,424 bytes
in separate invocations. These are local results on a shared EPYC 9V74.
They do not establish production performance.

## Window versus #63

Each cell gives the median of #63 time divided by window time within
balanced rounds. Values above 1 favor the window.

| Sample | A | B |
|---|---:|---:|
| Full · -i | 1.167× | 1.155× |
| Full · -H -i | 1.338× | 1.313× |
| Long · -i | 1.164× | 0.897× |
| Long · -H -i | 1.010× | 1.404× |
| Wrapped · -i | 1.291× | 1.226× |
| Wrapped · -H -i | 1.484× | 1.422× |

The long plain index has no consistent winner. This 2.38 MiB subset
takes less than a millisecond in many trials. Long records with headers
also showed substantial variability. Avoid extrapolating these ratios.

* Full uses all 20,000 MMseqs2 example records, 11,434,968 bytes.
* Long keeps the 1,439 records of at least 1,000 residues with original bytes.
* Wrapped reformats the full sample at 60 residues per line. These three
  views share data. They are neither independent cohorts nor full Swiss-Prot.

## All commands

Range of the two run medians for elapsed time (ms) and input throughput
(MiB/s). RSS is the largest observed per-process value in KiB across both
runs. Only -i is available for #65. The two median times may give a
different ratio from the paired within-round comparisons above.

### Full · -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 4.38–5.70 | 1912–2491 | 13,208 |
| Rust #56 | 4.12–4.80 | 2270–2646 | 13,200 |
| Blood #65 | 3.59–4.15 | 2631–3036 | 12,528 |
| Blood #68 | 3.90–5.07 | 2151–2798 | 12,384 |
| Blood stream | 4.34–4.64 | 2353–2514 | 1,328 |
| ASM #63 | 2.65–2.96 | 3679–4113 | 11,592 |
| ASM read | 2.81–3.54 | 3077–3887 | 416 |
| ASM window | 2.25–2.56 | 4255–4851 | 672 |

### Full · -H -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 4.76–6.33 | 1723–2291 | 13,644 |
| Rust #56 | 4.27–5.33 | 2048–2552 | 13,640 |
| Blood #68 | 3.65–4.22 | 2587–2990 | 12,396 |
| Blood stream | 4.48–5.40 | 2020–2432 | 1,352 |
| ASM #63 | 3.28–3.69 | 2955–3321 | 12,088 |
| ASM read | 2.64–3.17 | 3435–4137 | 412 |
| ASM window | 2.39–2.89 | 3769–4560 | 676 |

### Long · -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 1.52–2.34 | 1016–1563 | 3,968 |
| Rust #56 | 1.60–2.06 | 1155–1486 | 3,984 |
| Blood #65 | 1.24–1.99 | 1191–1923 | 3,432 |
| Blood #68 | 1.28–1.53 | 1551–1856 | 3,440 |
| Blood stream | 1.41–1.85 | 1282–1687 | 1,232 |
| ASM #63 | 0.55–0.74 | 3195–4301 | 2,436 |
| ASM read | 0.79–1.06 | 2231–3017 | 316 |
| ASM window | 0.45–0.78 | 3026–5241 | 552 |

### Long · -H -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 1.71–3.35 | 709–1391 | 4,028 |
| Rust #56 | 1.68–2.71 | 877–1410 | 4,040 |
| Blood #68 | 1.28–2.13 | 1113–1854 | 3,472 |
| Blood stream | 1.60–2.82 | 843–1488 | 1,308 |
| ASM #63 | 0.59–1.27 | 1872–4049 | 2,528 |
| ASM read | 0.79–1.23 | 1934–3005 | 352 |
| ASM window | 0.63–0.84 | 2821–3795 | 584 |

### Wrapped · -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 4.05–5.03 | 2194–2728 | 13,268 |
| Rust #56 | 3.75–4.79 | 2306–2948 | 13,280 |
| Blood #65 | 3.90–4.97 | 2223–2829 | 12,672 |
| Blood #68 | 3.77–4.72 | 2337–2929 | 12,536 |
| Blood stream | 4.92–5.94 | 1858–2243 | 1,324 |
| ASM #63 | 3.06–3.49 | 3162–3613 | 11,728 |
| ASM read | 3.19–3.61 | 3054–3460 | 416 |
| ASM window | 2.40–2.82 | 3916–4593 | 672 |

### Wrapped · -H -i

| Program | ms | MiB/s | RSS |
|---|---:|---:|---:|
| Stock Rust | 5.31–6.09 | 1814–2080 | 13,780 |
| Rust #56 | 4.46–5.48 | 2015–2475 | 13,788 |
| Blood #68 | 4.52–5.36 | 2059–2443 | 12,536 |
| Blood stream | 5.62–6.52 | 1693–1964 | 1,376 |
| ASM #63 | 4.01–4.62 | 2388–2751 | 12,224 |
| ASM read | 3.83–4.26 | 2593–2880 | 416 |
| ASM window | 2.75–3.21 | 3435–4011 | 676 |

## Startup

Median microseconds over 32 balanced rounds in -i mode on CPU 4.
The raw receipt contains both modes. Very short static processes often
exited before the sampler saw them and returned zero from wait4.
Their startup RSS is unknown.

| Program | Empty | One record |
|---|---:|---:|
| Stock Rust | 1812 | 1832 |
| Rust #56 | 1656 | 1501 |
| Blood #65 | 1300 | 1414 |
| Blood #68 | 1307 | 1413 |
| Blood stream | 1350 | 1467 |
| ASM #63 | 239 | 264 |
| ASM read | 221 | 267 |
| ASM window | 220 | 252 |

## Scope and checks

* A and B pinned one timed child at a time to CPUs 4 and 5 respectively.
  Warm tmpfs, fresh fork through wait4 including output, then cmp outside
  the timer. Two balanced cycles per cell (32 or 28 rounds).
* Timed wait4 ru_maxrss and three separate untimed probes per program
  and cell using Linux VmHWM and smaps_rollup Rss. Sampling can miss peaks.
  The observed maximum includes file-backed pages. Zero is treated as
  unknown in observed_peak_KiB. The cap excludes the launcher, harness and
  filesystem cache. Both outputs and input digests are recorded.
* A separate end-to-end build check used a warm disk-backed working
  directory on CPU 0 with one cycle, 452 matched outputs. Window ratios
  were 0.944× and 1.792× on full, 1.066× and 1.184× on long (-i then -H -i).
  All timed executable hashes match A and B. The 37-byte test build
  differs in ELF metadata only. The disk run is kept separate.
* Two preliminary tmpfs screens with identical window machine code gave
  full 1.209× / 1.185× and 1.509× / 1.507×, long 1.107× / 0.993× and
  1.029× / 1.079×. These informed development and are excluded from A/B.
* Each assembly build passed 572 edge comparisons plus error propagation.
  The extended fuzz suite returned 2,376 exact outputs across three builds.
  Both window sparse tests passed across 4 GiB under the cap.

## Reproduce

Use the [offline prerequisites](README.md) with an existing checkout of
the pinned MMseqs2 revision. Select CPUs from the allocation. Use executable
local scratch for builds. Place the input directory on tmpfs for warm runs.
The A/B runs also used tmpfs for the output via qualify.py with prebuilt
binaries. No source FASTA or generated index is bundled here.

```bash
set -euo pipefail
s=experiments/native-blood/stream
d=$(mktemp -d /dev/shm/ufasta.XXXXXX)
python3 -B "$s/sample.py" "$MMSEQS/examples/DB.fasta" "$d/inputs"
for core in 4 5; do
  bash "$s/replay.sh" --asm "real-$core.json" --all --window --sample-rss \
    --cpu "$core" --cycles 2 --file "$d/inputs/full.fa" \
    --file "$d/inputs/long.fa" --file "$d/inputs/wrapped.fa"
done
bash "$s/replay.sh" --asm startup.json --all --window --startup --sample-rss --cycles 2 --cpu 4
```
