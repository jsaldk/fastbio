# Standalone sequential windows

Run in the FastBio checkout on Linux x86-64-v3 with 4 KiB pages outside Puma.
Use a fresh destination. The builder reads the pinned #63 formatter from the
local Git object store or from `$ASM_SOURCE/decimal/decimal.S` and verifies
its SHA-256. It runs the existing ufasta fuzz suite. No network or install.

```bash
p=experiments/native-blood/stream/ports
python3 -B "$p/build.py" ./window-bin
./window-bin/ufasta-sizes -i "$SWISS_PROT" > sizes.tsv
./window-bin/ufasta-sizes -H -i "$SWISS_PROT" > header-sizes.tsv
```

The preferred standalone configuration is `window-seq` in
[stream_arms.py](../stream_arms.py). This uses the same [stream.S](../stream.S)
and flags as the sweep. It retains a single file descriptor, gives
POSIX_FADV_SEQUENTIAL once and replaces a reserved mapping one window at a
time. Use only a stable, plain regular file. The old buffered build remains
available via [replay.sh](../replay.sh).

To recover the original full-file comparison from the saved sweep, run
`python3 -B "$p/full.py" "$WARM_JSON" "$COLD_JSON"`. The extractor checks
the job IDs, source and input prefixes, flags, cache observations, round
counts and output identity across cache states. It uses file-1 only and
computes the median of within-round stock/window-seq ratios. Do not count
the byte-identical rewrap as another corpus.

## Two narrow FASTA experiments

Build with `--next` in a fresh directory. This also runs independent native
edge tests on each scanner, including short reads, window seams, huge records,
a 600-protein fixture, malformed input and a failing output device.

```bash
python3 -B "$p/build.py" ./trial-bin --next
./trial-bin/fx2tab-window-seq "$SWISS_PROT" > lengths.tsv
./trial-bin/seq-window-seq "$SWISS_PROT" > clean.fa
python3 -B "$p/bench.py" ./trial-bin --swiss "$SWISS_PROT" \
    --seqkit "$SEQKIT_FAST" --seqtk "$SEQTK_FAST" --output fasta.json
```

- `fx2tab` targets `seqkit-fast fx2tab -j 1 -n -i -l FILE`. Count validated
  letters in registers and format the length once per record with #63.
- `seq` targets `seqtk-fast -@ 1 seq -C -l 0 FILE`. Strip comments and
  line breaks, preserve case and copy the validated AVX2 prefix to the
  output buffer. Finish a record with one newline.

Both accept one nonempty, plain, stable FASTA, starting with a header.
Use printable ASCII IDs separated from comments by space or tab, nonempty
letter-only bodies, LF or CRLF and an optional final newline. No FASTQ,
gzip, pipes, gaps, stops, extra flags or in-place output. Inputs outside
this subset are unsupported. An error after a flush can leave partial
output, so discard it on nonzero exit. These are experimental commands
with no automatic dispatch. Neither holds an entire protein in memory.

## Native comparison

Use two CPUs and node-local scratch. Set SEQKIT_FAST and SEQTK_FAST to
absolute paths of prebuilt release Rust controls from the same checkout.
Record the checkout revision and build settings alongside the JSON.
Alternatively submit from the repository root to a non-Puma partition.

```bash
sbatch --parsable --partition="$NON_PUMA_PARTITION" "$p/next.sbatch" \
    "$SWISS_PROT" "$SEQKIT_FAST" "$SEQTK_FAST"
```

Each tool compares Rust with buffered read and windowed mmap, each with
and without sequential advice. One cycle gives ten rotated and reversed
rounds. Every trial runs in a fresh process on one CPU and writes to a real
file. Measurements include process launch through wait4. One tiny warm
record estimates startup. Full Swiss-Prot and the original records at
least 1,000 residues long get warm and cold trials. Verified mincore
residency applies to a private input copy, not the device cache.
The harness checks every output through EOF with cmp. It also checks
each assembly arm under a separate 999,424-byte address-space limit.
Report the largest observed wait4, VmHWM or smaps RSS. Sampling can
miss peaks. An unknown full/long peak or a peak of at least 1,000,000
bytes fails the gate. Retain the report even on a failed RSS gate.

## Where to try this next

- BlastMask and WindowMasker currently load FASTA into arenas.
  Try bounded batches while preserving full records and output order.
- Bedtools already advises sequential access. Test a bounded scan for
  sorted BED merge, carrying a partial line and the active interval.
- Makeblastdb builds FASTA spans up front. Measure a streaming ingest
  pass separately from database indexing and sorting.
- Mash already buffers input. Profile the line reader and sketching
  separately before replacing either.

Memory limits apply to these standalone scanners only. Index structures,
sketches and per-record computation require separate measurements.
