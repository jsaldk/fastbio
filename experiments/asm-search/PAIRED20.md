# Paired assembly search tuning

Run from `experiments/asm-search` on Linux x86-64 with AVX2/FMA, GNU
binutils, Python 3.10+ and independently built CPU references.
See [ALIGN.md](ALIGN.md) for mode 1, input constraints and output fields.
All candidates are statically linked assembly. Python builds, schedules
and compares commands. No candidate calls a reference executable.

## Two output contracts

Choose `fastbio` to reproduce FastBio, or `stock` to reproduce MMseqs2
20-ae60e or Foldseek 11-b853a93. They can select different traceback
paths and report different statistics. Keep their TSVs and speedups
separate. No sorting, rounding or numeric tolerance is applied after output.

Each run captures one reference command with one thread. All timed
outputs must match that nonempty ordered 13-column TSV byte for byte.
Each candidate uses the requested CPU count. In the confirmation run
the reference uses that same CPU count and affinity. A multithreaded
upstream run may change row order. The run then exits 3 and reports no
speedup. To check for this, repeat with one thread on both sides in a
fresh directory.

## Local examples

Use a clean checkout. For the public examples only, `bash fetch_examples.sh`
downloads pinned releases and fixtures from GitHub and verifies them.
Stock Foldseek embeds the supplied model after checking its Git blob ID.
Use `--weights` with the original evalue_nn.kerasify.

```bash
python3 -B test_trace.py
python3 -B check_many.py --wide --knob 4 fastscore.s
python3 -B paired20.py aa stock "$Q" "$FULL_SP" "$MMSEQS" "$OUT/aa-stock" --threads 16 --enhanced
python3 -B paired20.py aa fastbio "$Q" "$FULL_SP" "$MMSEQS_FAST" "$OUT/aa-fastbio" --threads 16 --enhanced
python3 -B paired20.py ss stock "$PDB" "$TARGETS" "$FOLDSEEK" "$OUT/ss-stock" --threads 16 --enhanced --weights "$WEIGHTS"
python3 -B paired20.py ss fastbio "$PDB" "$TARGETS" "$FOLDSEEK_FAST" "$OUT/ss-fastbio" --threads 16 --enhanced
```

Q and FULL_SP must be seekable protein FASTAs. PDB is one single-model
PDB, potentially with multiple chains. TARGETS can be another PDB, or a
.tsv file listing sorted absolute .pdb paths with a final LF and unique
stems. The two references take that list as a file, and the assembly
launcher receives the same paths in order. Oversized argument lists
fail instead of splitting the database, which would change selection
and E-values. Keep files immutable and use fresh node-local scratch.

## Foldseek checks

The FastBio build recovers the first reverse peak on the two prefixes.
If the forward traceback already starts there and lies inside the first
band, its path is unchanged. Otherwise it retries the clipped alignment
with FastBio's expanding band. The stock build uses its own reverse
block traversal and fits the E-value model once per query.

After fetching the examples, `build/stock/panel2.pdb` and
`build/stock/targets.tsv` exercise all 26 chains against all 26 original
files, including self matches. The disjoint `panel0.pdb` and `panel1.pdb`
inputs exercise a smaller search in either direction. Keep their timings
separate. Converting PDB and launching a process are part of each timing.

## Reading the results

- The four plans use window MiB / refill KiB / query count of 1/64/16,
  4/128/32, 16/512/32 and 32/1024/64. Each crosses five implementations
  or worker schedules. First measure every kernel at 4 MiB. Then prioritize
  configurations by median observed throughput among exact trials.
  All 20 must complete before a winner can be selected.
- `--enhanced` adds inline result storage, private replay buffers and
  an AVX-512BW prefilter on compatible CPUs for the long striped kernels.
  For up to 1,536 positions it holds 1–24 stripes in ZMM registers.
  Use homogeneous CPU allocations for direct assembly builds with WIDE.
- Use `--peak` for the experimental MMseqs score-only path. It subtracts
  the bias once at profile construction. Signed saturating addition then
  updates a stripe in one operation. The first score above 255 minus the
  bias fixes the maximum, so the kernel can cap just the final peak.
  Unsuitable deltas fall back to the unsigned scorer. Test with
  `python3 -B check_many.py --wide --peak --knob 4 fastscore.s`.
- `manifest.json` records fingerprints and placement. `runs.jsonl` contains
  commands, timings, peak RSS and output digests. `iterations.jsonl`
  records selection evidence. Increase `--samples` for short commands.
  The first mismatch is retained. Exit 2 means incomplete or no exact build.
  A measured ratio below 2 remains a miss even if the run succeeded.
- `summary.json` reports median paired reference time divided by candidate
  time over four warm pairs, alternating order. Times include process
  startup, encoding, full search and writes. The Linux wait4 RSS is the
  process high water mark. It does not sum concurrent child processes.
  Hashing warms the input. Phase timings use separate instrumented builds.
- The winner is remeasured on the same data. To check generalization, use
  `--fixed KERNEL PLAN` with the two integers from the summary, the same
  enhancement setting, a fresh output directory and independent inputs.
  Recheck every byte. Never extrapolate example performance to a full DB.

## Scheduler

Use one task on one non-reserved host with 16 CPUs. Each submission runs
both references sequentially, including the second if the first fails a
byte gate. Export RESERVED_HOST and absolute paths in the variables above.
Submit once per tool from this directory. Use an existing OUT directory.
Set `AA_PEAK=1` in the exported environment for the signed MMseqs sweep.
Otherwise the scheduler uses the unsigned kernel. Foldseek is unaffected.

```bash
sbatch --parsable --exclude="$RESERVED_HOST" paired20.slurm aa
sbatch --parsable --exclude="$RESERVED_HOST" paired20.slurm ss
```

Choose the appropriate CPU partition and wall time for the local data.
The per-command timeout defaults to 3,600 seconds. Adjust COMMAND_TIMEOUT
for larger inputs.
