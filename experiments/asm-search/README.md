# Standalone amino acid and 3Di ungapped searches

Both Linux x86-64 programs are handwritten assembly from the ELF entry point through FASTA parsing, query profiles, parallel scoring, selection and TSV output. They implement the exhaustive mode 1 prefilter on already encoded input. There is no structure parser, 3Di encoder, seed index, gapped alignment, E-value calculation, coordinate refinement or final alignment report in these programs. Use separate tests for those stages. A match here cannot qualify a complete search command.

## Build and run

Use an AVX2/FMA Linux host with GNU binutils and make. Use a fresh build directory. The default target builds only the two standalone programs. The audit checks for dynamic loaders, shared dependencies and undefined symbols.

```bash
cd experiments/asm-search
make audit
build/mmseqs-ungapped query.fa target.fa 16 300 15 1 > aa.tsv
build/foldseek-ungapped query.3di.fa target.3di.fa 16 300 30 1 > ss.tsv
```

The positional arguments are query FASTA, target FASTA, threads (1–256), maximum hits per query, exclusive score floor (0–255) and composition correction (0 or 1 at scale 1.0). Use = for the target to enable same-database identity handling. An explicit path always selects a cross-database comparison. Inputs must be uncompressed, seekable, nonempty FASTA with nonempty records and alphabetic residues. Spaces and tabs inside sequences are ignored. B, J and Z encode D, L and E. U and O map to X. Lowercase AA targets are masked as X. Foldseek inputs must be 3Di token FASTAs, never AA FASTAs or coordinate files. For an existing structure database, export its _ss component using tools/foldseek-fast/asm/export_3di.py. Keep the FASTA headers for mapping the numeric results back to source keys.

Each TSV row contains zero-based query and target ordinals in input order, integer ungapped score and zero diagonal. Keep every score strictly above the floor plus identity candidates in self mode. Rank by descending score then increasing target ordinal and truncate per query. Foldseek raises the self score to 255. No additional coverage restriction is applied.

The BLOSUM62 table uses the repository matrix with bit factor 2 and zero bias. The 3Di table uses MAT3DI_RAW at scale 2 and the Foldseek prefilter's 0.15 composition factor. Both use a 40-residue correction window and the saturating byte recurrence in the shared assembly scorer. Scoring costs scale with the product of total query and target residues. Benchmark representative queries before large stress cases.

## Verify

```bash
make check
```

The check needs an offline Rust toolchain, locked crate cache, the existing FastBio CPU build dependencies and Python 3. It builds separate reference executables using the original FastBio profile and scorer implementations with no assembly feature enabled. These are test programs only. The suite compares complete output bytes at thread counts up to 16, including cross-database, self, masked targets, vector tails, saturation, ties, multiple batches, a long query and output flushing. It rejects malformed FASTA. The Rust test programs are scoring references, not stock end-to-end speed baselines.

Use one scheduler allocation and one process with local worker threads. For Slurm request one node, one task and the desired CPUs per task. For Grid Engine use a shared-memory PE confined to a single host. Pass the allocated CPU count to the command. No MPI or distributed sharding. Each worker uses a private profile and DP scratch. Up to 32 query rows share a byte per target per row, plus private input maps, record descriptors, output buffers and a top-hit array. Use the same input bytes, settings and CPU affinity for both runs. Compare with cmp before reporting timing, and preserve stderr, checksums and the scheduler receipt.

## Paired timing after the checks pass

Use Python 3.9+ on Linux. Set EXCLUDE_HOST to the reserved hostname fragment and exclude that host in the scheduler. Use fresh output directories. Provide a small typical-length query set first. Run long queries and extra structure sets separately.

```bash
python3 -B bench.py aa query.fa target.fa aa-results --threads 1 4 16
python3 -B bench.py ss query.3di.fa target.3di.fa ss-results --threads 1 4 16
```

The test programs and the assembly binaries run sequentially with matching CPU affinity. For each thread count, both binaries warm up once and then alternate order for four measured pairs by default. Each invocation includes FASTA parsing, scoring, ranking and output. Every output, including each warm-up, must match the initial nonempty single-thread reference byte for byte. Any difference stops the comparison and keeps both files. The summary contains median elapsed seconds and paired ratios for this prefilter workload only. Report a win only with at least 75% of paired runs faster and a median ratio above one in both orders. The JSONL records contain Linux wait4 peak RSS in KiB. Null means unavailable. The test binary uses the FastBio CPU scoring library and a separate parser and sorter, so its timing is not a stock tool or full workflow result.
