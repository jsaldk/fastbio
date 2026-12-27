# CPU search with upstream MMseqs2 and Rust

Compare the official Linux AVX2 binary for [18-8cc5c](https://github.com/soedinglab/MMseqs2/releases/tag/18-8cc5c) with GCC LTO + PGO, Clang ThinLTO + PGO and [Rust #55](https://github.com/jsaldk/fastbio/pull/55). An optional fifth binary tests the experimental Rust linear search filter. Nothing changes the installed tools.

## Prepare a single node job

Run on a CPU host with AVX2, Linux, Bash, GCC and G++, Clang and Clang++, matching LLVM tools (LLD, llvm-ar, llvm-ranlib, llvm-profdata, compiler-rt and libomp), CMake 3.x, Ninja, xxd or Perl, zlib headers, Git, Python 3.9+ and Rust. Stage all inputs before submission. Each path must be absolute, visible on the worker, and free of whitespace. Build and execute on the same host because the compiler targets its native CPU. The output directory must be new.

- Set UPSTREAM to a clean git checkout of tag 18-8cc5c and STOCK to the extracted official executable. Check the release archive SHA-256 against bd9b0234da5949ad528d5b5f9ea4cda9c1e23dce14b46c0791d4d919a76e61ce.
- Use separate clean FastBio checkouts. PR55 must be at bba6101bad902592d6f0c2ab4fe7b2be421fb232. CANDIDATE, if set, should support FASTBIO_LINSEARCH_STOCK=1. Run cargo fetch --locked with each tools/mmseqs-fast/Cargo.toml manifest on the staging machine. The job builds offline.
- TARGET is the approved full Swiss-Prot snapshot of 575,748 records. SEARCH_Q and LINEAR_Q contain 1,000 and 10,000 evaluation queries. TRAIN contains separate profile-training queries with hits in both modes. Use uncompressed FASTA. The script checks counts, fingerprints each file, rejects overlapping training IDs or sequences, and keeps both training and evaluation inputs fixed. Verify dataset provenance against your own hashes.
- Select an approved CPU queue. Set EXCLUDE_HOST to a reserved hostname fragment. The execution guard checks host and allocation metadata before any build. Site-specific scheduler exclusions must also prevent placement on reserved hosts.

If only TARGET and LINEAR_Q are available, derive a new, explicitly labelled evaluation split. This selects the first 1,000 complete records from LINEAR_Q for standard search and removes training records with matching IDs or normalized sequences anywhere in the 10,000 queries. Use a fresh directory and retain inputs.json. Use existing frozen splits directly when available.

```bash
d="$PWD/tools/mmseqs-fast/experiments/upstream"
python3 -B "$d/stage.py" "$TARGET" "$LINEAR_Q" "$UPSTREAM/examples/QUERY.fasta" "$INPUTS"
SEARCH_Q="$INPUTS/search.fa"
TRAIN="$INPUTS/train.fa"
```

From the FastBio checkout containing these scripts, set the paths above and OUT. Prepare the Bash argument list once.

```bash
d="$PWD/tools/mmseqs-fast/experiments/upstream"
args=("$d" "$OUT" 16 "$UPSTREAM" "$STOCK" "$PR55" "$TRAIN" "$TARGET" "$SEARCH_Q" "$LINEAR_Q")
if [[ -n ${CANDIDATE:-} ]]; then args+=("$CANDIDATE"); fi
export EXCLUDE_HOST
```

Submit once using the site's scheduler. All compiler builds, training passes and comparisons run sequentially within one allocation. Set the time, account and memory options according to local requirements. Use a worker environment with the toolchains on PATH.

### Grid Engine

SGE_PE must be the site's shared-memory parallel environment with allocation rule $pe_slots. Use an approved SGE_QUEUE. The run verifies NSLOTS and the sum of PE_HOSTFILE slots on the actual execution host. A distributed 16-slot allocation fails before compilation.

```bash
qsub -terse -cwd -S /bin/bash -N mmseqs-pgo -q "$SGE_QUEUE" -pe "$SGE_PE" 16 \
    -v EXCLUDE_HOST "$d/run.sh" "${args[@]}"
```

### Slurm

```bash
sbatch --parsable --job-name=mmseqs-pgo --partition="$CPU_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --exclude="$EXCLUDE_HOST" \
    "$d/run.sh" "${args[@]}"
```

## Read a run

Check allocation.json against the scheduler job record. It records the actual scheduler ID, host, threads and CPU affinity. A submission ID alone does not establish execution. There is one multithreaded search at a time, no MPI. Compilation uses up to eight jobs. GCC uses atomic profile updates and reuses the same object paths. Clang merges raw profiles from workflow children. Both use native Release settings and OpenMP. See each build.json and compile log. To add an LTO-only control manually, pass --lto-only-control to build.py, then --extra gcc-lto=/absolute/path/to/mmseqs-lto or the corresponding Clang argument to compare.py.

Both workflows perform a separate one-thread stock check followed by a warm-up and six paired rounds, rotating and reversing the execution order. Standard search uses prefilter mode 0. Linear search sets --seed-sub-mat blosum62.out on every arm. Timed sections include process launch, database setup, searches and output writes. The output check and temporary directory cleanup run after each timing. Peak RSS is the Linux wait4 per-process maximum, not a simultaneous process-tree total.

Read each summary.json and results.jsonl. Every raw m8 file and command log is retained. The strict gate compares bytes against the fixed multithreaded stock warm-up and each round's stock output. A separate serial comparison diagnoses stock order instability. Duplicate-aware sorted 12-field rows diagnose order changes, missing pairs, changes and extras. Neither row equality nor serial equality overrides a byte failure. An exact match on one dataset says nothing about untested datasets.

Exit 0 means every arm passed the byte gate. Exit 3 preserves the measurements and reports a parity failure after both workflows. Missing or malformed outputs, empty stock reference, allocation errors and failed processes abort. A failed arm has no qualified speedup. Run the tests from this directory with python3 -B -m unittest discover -v.

## Diagnose changes in query order

The native parallel writer can emit the same rows in different orders. To isolate that effect, run the following check separately on the same host after a replay. Set EXE to the official binary or either upstream rebuild, WORKFLOW and QUERY to the corresponding workflow and evaluation FASTA, and SERIAL to that workflow's one-thread stock hits.m8 under the -1 directory. Use an unused absolute directory for CHECK.

```bash
bash "$d/check-order.sh" "$EXE" "$WORKFLOW" "$QUERY" "$TARGET" 16 "$SERIAL" "$CHECK"
```

This repeats the threaded search and retains raw.m8. It copies the complete alignment database in query key order with createsubdb, then runs convertalis with one thread. The exporter only reads this run's own results. The check compares all raw and exported rows including duplicates before comparing ordered.m8 byte for byte with the untouched serial file. No results are repaired or discarded. A successful export only establishes equality for this additional output path. It leaves the benchmark verdict unchanged and earns no speedup. Allow scratch space for the retained intermediate database and external sorting during the check.
