# Which regression cases reach new code?

Run the same build on a baseline suite and on each proposed case independently.
The analyzer reads local coverage data only. It never executes a test or a path
from a report. Use a separate directory per tool, build and backend.

```sh
python3 scripts/diagnostics/coverage_gaps.py --tool mmseqs-fast \
  --baseline runs/base.info --cases runs/candidates \
  --budget 10 --out runs/coverage.json
python3 -m unittest discover -s scripts/diagnostics -p test_coverage_gaps.py
```

Omit `--cases` for the baseline gaps alone. The directory scan is nonrecursive
and accepts `.info`, `.lcov`, `.gcov.json` and their gzip variants. You may also
repeat `--case name=path`. Use a consistent source root and export filter across
the entire suite. Keep the executable digest and command line with the run.
The analyzer rejects mismatched source line or branch inventories, but two
builds with the same inventory can still have different behavior.

## Collect reports

Use isolated scratch directories and approved local fixtures. Check exit status
and output parity independently before accepting a new case. For a Rust build
instrumented with `RUSTFLAGS="-C instrument-coverage"`, or Clang using
`-fprofile-instr-generate -fcoverage-mapping`, use the matching LLVM tools.
Set `bin` to the instrumented executable's absolute path. In a fresh per-case
directory run the test with `LLVM_PROFILE_FILE="$PWD/%p-%m.profraw"` exported,
then run

```sh
llvm-profdata merge -sparse ./*.profraw -o run.profdata
llvm-cov export -format=lcov -instr-profile=run.profdata "$bin" > run.info
```

For GCC builds with `--coverage`, start each case with clean counters in a
disposable build directory. After the test, `gcov -b -j file.gcno` produces
`file.gcov.json.gz` for one translation unit. Use LCOV to aggregate multiple
units into one trace per case. For Python, export `coverage lcov -o run.info`
from a separate coverage.py run per case with the same source filters. Include
untouched files in every export. Host counters do not measure CUDA kernels.

## Read the result

- A selection adds the most currently uncovered line and branch outcomes,
  worth one point each. Ties use case names. Overlapping cases only receive
  credit for additional outcomes. A zero budget leaves the baseline unchanged.
- Gap rows rank remaining source locations by the number of untested outcomes,
  then file and line. `--limit` caps displayed gaps only. Counts include all
  sites and coalesce repeated observations of the same outcome.
- Zero instrumented branches means no branch evidence. Line and branch coverage
  cannot establish full path coverage, correctness or execution speed. Use a
  separate release build for timing.
