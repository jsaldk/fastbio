# What made FastBio faster

A field guide to the measurements in FastBio pull requests. Start with the
slowest stage of a real command and choose a matching experiment below.
Each link leads to the original measurement. Results describe that revision,
input and hardware. Some are experiments on PR branches. Speedups against
different baselines cannot be multiplied.

[Loaders](#loaders) · [Sequence processing](#sequence-processing) ·
[CPU languages](#cpu-languages) · [GPU placement](#gpu-placement) ·
[Porting checklist](#porting-checklist)

## Choose the first experiment

| Signal in a profile | First experiment |
|---|---|
| Twice the input takes four times as long | Count bytes scanned per output byte |
| RSS grows with the largest record | Stream fields through a bounded writer |
| RSS grows with record count | Try a flat byte arena and offsets |
| Many cores wait at the same barrier | Measure work per worker and the slowest chunk |
| Hot inner loop, few accepted hits | Vectorize candidate generation, verify survivors exactly |
| GPU has gaps between tiny kernels | Time a captured stage with buffers reused |
| Fast kernel, slow command | Measure packing, copies, synchronization and output |

## Loaders

### Scan each byte once

In [fastmanifest #141](https://github.com/jsaldk/fastbio/pull/141), walking a
JSON string one Unicode character at a time repeatedly validated the remaining
suffix. A 1.33 MB input triggered about 2.66 GB of validation. Taking complete
literal spans between escapes reduced the 4,000-path Unicode CLI case from
**309.177 to 7.649 ms**. The ASCII case moved from 8.642 to 7.583 ms.

Count visited bytes before optimizing the decoder. Test long literals,
alternating escapes, truncated code points and malformed sequences. Keep the
same rejection behavior and positions.

### Bound memory in decompressed bytes

[SeqKit #136](https://github.com/jsaldk/fastbio/pull/136) overlaps reads and
decompression, restores input order and lets the consumer apply backpressure.
For seekable files, positional reads let workers share a file without sharing
a cursor. Pipes need a forward-only path. A single giant record also needs
streaming output or it will defeat the queue limit.

| 16-thread workload | Wall time and peak RSS |
|---|---|
| chr250, fx2tab | 0.740 → 0.320 s · 738.7 → 6.2 MiB |
| mm560, stats | 4.420 → 0.820 s · 9.1 → 66.4 MiB |

The second workload bought throughput with memory. Size the queue against
the resident budget **per concurrent process**. Account for the next chunk
waiting to be emitted, stalled writers and worker scratch space. Inspect the
[FastGZ implementation](tools/seqkit-fast/src/fastgz.rs) for cancellation and
limits on in-flight work. Test multi-member gzip, CRC and size failures, an
early reader exit, and a slow pipe.

### Preserve observable failures

[Blastfmt #139](https://github.com/jsaldk/fastbio/pull/139) bounded interval
export buffering. At 80,000 synthetic XML records the run fell from 159.00 to
109.02 ms and from 144,044 to 12,776 KiB. At 10,000 records on disk it went
from 18.25 to 19.57 ms. The 4 MiB writer also preserved which error wins
when a full disk and a malformed later record compete. Include that ordering
in the test suite before changing flush cadence.

### Keep the data in the form the caller consumes

[HMMER #143](https://github.com/jsaldk/fastbio/pull/143) used flat storage
and offsets in [sequence I/O](tools/hmmer-fast/src/seqio.rs) and gated reuse
in the [driver](tools/hmmer-fast/src/driver.rs). A 64-model, eight-thread
Swiss-Prot run on 575,748 sequences cut peak RSS from **190.1 to 115.6 MiB**
with essentially flat time, 8.1720 to 8.2013 s. Cache decoded data only if it
fits and a later pass will use it.

For a Python caller, fuse decoding and parsing in a single native call per file.
The [NextLib #145 experiment](https://github.com/jsaldk/fastbio/pull/145)
used a bounded thread pool and performed that work outside the GIL. A warm mixed batch of
1,357 CATH files at four workers took **4.029 → 0.354 s**. The raw gzip wrapper with copying and budget checks ran at
0.62–0.99× the speed of the bare reader. The valuable change was eliminating
intermediate work. Keep the full parser for unsupported records and any
consumer that needs ligand, metal or other atom information.

## Sequence processing

### Filter cheaply and preserve the exact decision

[DIAMOND #142](https://github.com/jsaldk/fastbio/pull/142) used buffered
reads and AVX2 masks to test multiple repeat periods before reconstructing
the exact intervals. Dense inputs can make storing candidates expensive.
Bound that storage, fall back to the scalar implementation and preserve
output order across chunk boundaries.

At eight threads the Swiss-Prot build took **3.1049 → 0.4731 s** with
246.1 → 243.7 MiB peak RSS. Searches improved 1.56–1.60× against the prior
FastBio implementation. Equality to that implementation and equality to
upstream are separate checks. The upstream hit-count discrepancy remains a
separate question. AVX-512 compilation alone supplies no runtime evidence.

A second example is the [adaptive FAMSA #146 trial](https://github.com/jsaldk/fastbio/pull/146#issuecomment-8240568014).
An exact composition bound helps when many candidates can be ruled out cheaply.
Sample its rejection rate, turn off an unproductive filter and resample as
the workload changes. Against #140, the 16-thread RVP tree stage sped up
2.14× and the command went from 66.38 to 48.079 s. SDR went from 22.94 to
22.591 s. The single-thread P450 run went from 234.198 to 234.966 s. Test
both sides of the crossover.

### Move synchronization out of the hot loop

The [MMseqs #144 experiment](https://github.com/jsaldk/fastbio/pull/144)
kept workers alive between phases and changed how multi-hit work was
distributed. On RVP easy-linclust with eight threads, upstream took 2.051 s,
the earlier FastBio baseline 0.393 s, the intermediate #130 version 0.465 s
and the revised version **0.355 s**. Peak RSS fell from 103.8 to 69.7 MiB
versus the FastBio baseline. All 93,681 assignments matched on this case.

Instrument per-worker candidates, longest run, barrier waits and temporary
bytes. Partition skewed bins by expected comparisons. Reconstruct the
original tie order during reduction. Include duplicate keys, a single huge
bin and empty partitions.

### Time the entire search

[Foldseek #131](https://github.com/jsaldk/fastbio/pull/131) combined SIMD
prefix maxima in traceback with work on encoding and caching. On the CATH50
100-query case at eight threads, traceback went from 4.594 to 1.551 s.
The separate ungapped end-to-end comparison went from 4.146 to 3.720 s.
These are different measurements. Record exact hit identities, order, scores
and traceback as well as counts. Test sentinels, empty hits and ties at the
selection boundary.

## CPU languages

### Compare implementations on the same inputs

[MAFFT #115](https://github.com/jsaldk/fastbio/pull/115) rotated four
FFT-NS-2 implementations at 16 threads with byte equality to stock 7.526.
Here each cell gives seconds and peak MiB. BloodRust is the Rust build with
the optional profile. The standalone Blood program is a separate implementation.

| Implementation | P450 | RVP 5k |
|---|---:|---:|
| Rust SIMD | 24.890 / 2,243 | 0.739 / 121 |
| BloodRust | 25.160 / 2,255 | 0.726 / 122 |
| x86-64 assembly | 25.394 / 1,941 | 0.959 / 99 |
| Blood | 51.219 / 3,778 | 0.667 / 201 |

Rust was fastest on P450. Blood was fastest on RVP 5k. Assembly used the
least memory in both. The results can change with the implementation and
thread count. [The binary revision list in #109](https://github.com/jsaldk/fastbio/pull/109#issuecomment-8219834438)
shows why every comparison needs the exact binary and flags. Use the revision
IDs to disambiguate the inconsistent labels in that comment.

- **Rust**. Start with contiguous arenas, borrowed slices and worker-local
  scratch. Isolate unsafe SIMD behind a scalar reference and feature dispatch.
  Check tails at lane width minus one, lane width and lane width plus one.
- **C and C++**. When porting these patterns, expose a batched interface with
  explicit sizes, strides, ownership and lifetimes. Include conversion and
  allocation time. Keep a portable implementation for differential tests.
- **Assembly**. Inspect the generated hot loop first. Save a disassembly and
  measure cache misses and spills. Exercise unaligned access, tails, register
  preservation and all supported CPU paths. Benchmark the complete binary
  over several thread counts.
- **BloodRust**. Isolate the profile toggle. The [FAMSA #116 comparison](https://github.com/jsaldk/fastbio/pull/116)
  showed 1.000–1.017×. Check code generation and repeated-run variation
  before adopting a profile globally.
- **Blood**. Change layout and synchronization independently of the compiler.
  A [later MAFFT #119 revision](https://github.com/jsaldk/fastbio/pull/119#issuecomment-8216441624)
  used contiguous triangular storage, bitsets and balanced rescans.
  RVP 93.7k at 16 threads fell from 321.06 to 136.87 s with a 32.94 GiB
  peak. The large memory-saving alignment mode was outside that parity panel.

## GPU placement

**Choose stages independently.** In [FAMSA #140](https://github.com/jsaldk/fastbio/pull/140)
on an A5000, HomFam SDR took 104.17 s in stock 2.5.2, 43.65 s in the CPU
comparison, 12.73 s with the Borůvka hybrid, and **7.10 s** with CUDA Graph
Prim and CPU wavefront alignment. The last comparison changes the algorithm
and execution strategy together. Its 1.79× gain cannot be attributed to
graph capture alone.

The [WarpMSA progressive GPU trial in #132](https://github.com/jsaldk/fastbio/pull/132)
took Acetyltransf from 9.36 to 61.16 s over 4,405 waves. FastBio's own
opt-in GPU wavefront took 25.67 s versus 4.10 s for the hybrid on that
workload. Small dependent
waves can cost more to dispatch than they save in compute. Keep a CPU route
and measure the crossover by length, batch and dependency depth.

[BLASTP #135](https://github.com/jsaldk/fastbio/pull/135#issuecomment-8228395919)
also showed workload dependence. On long_q4, single-thread CPU time went
from 23.61 to 18.31 s and A5000 time from 1.81 to 1.58 s. The short held-out
GPU case was essentially flat at 3.11 to 3.10 s.

For a new CUDA port, time allocation, host packing, transfers, capture,
replay and final synchronization separately. Use device events for GPU stages
and synchronized wall time for the caller. Report the first request and
steady state, peak VRAM, transfers per batch, useful records and padded work.
Run a graph-off control using the same kernels and buffers.

## Porting checklist

1. **Freeze the comparison.** Record base and candidate commits, binary
   hashes, build profile, CPU ISA, GPU, thread affinity, input digest and
   command. Include a small case, a typical case and a highly skewed case.
2. **Make failure visible.** Compare files bytewise where promised. Otherwise
   state the tolerance, tie rules and scientific invariants in advance.
   Check malformed input, cancellation and memory limits.
3. **Run paired trials.** Alternate baseline and candidate order. Separate
   warm and cold caches. Save raw times, medians, spread, RSS and VRAM.
   Report single-thread performance alongside the production thread count.
4. **Account for the whole call.** Include indexing or packing and show
   break-even reuse. A 10× gain in a stage taking 20% of wall time can
   deliver at most 1.22× overall if everything else stays fixed.
5. **Record where it loses.** Keep the slower case as a regression fixture.
   Set a measured dispatch threshold or keep the alternative opt-in.
   Recheck the integrated revision against both the previous release and
   the upstream reference before changing a default.
