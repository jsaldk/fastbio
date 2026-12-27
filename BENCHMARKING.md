# FastBio optimization targets

For every published native tool and Python runner, optimize **wall time and
peak memory together**. Use the current release as the baseline. Compare
like-for-like inputs, options, precision, hardware, device, thread count,
cache state and output destinations. Keep setup, start-up and steady-state
comparisons distinct. Score each workload and device separately.

## What qualifies

1. **Exact parity is mandatory.** Require successful exits and byte-identical
   stdout, stderr, output paths and regular-file contents on every pair. A
   changed order, rounding difference, extra file, missing file or unstable
   baseline blocks qualification. Existing historical numbers and upstream
   tolerance tests alone do not qualify a new implementation.
2. **Measure elapsed time and peak memory.** Use the median paired baseline
   time divided by candidate time. Report the highest measured host RSS
   for each variant, in bytes. For accelerator runs also record peak device
   memory, separately. A zero or missing peak is inconclusive.
3. **Keep tradeoffs visible.** An improvement is faster with no peak increase,
   or uses less peak memory with no slowdown. Any combination of gain and
   loss is a tradeoff. Equal measurements are a tie. Avoid combining time
   and bytes into a weighted score. Repeat close results on independent
   workloads before changing any default.

The [scorer](scripts/benchmark_targets.py) reads the published tables in
[README](README.md) at run time. It excludes the additional catalog. No
tool-specific runtime is changed. The 1 MB target applies to the bounded
ufasta assembly experiment only.

## Single-process CPU comparison

Run from the root on Linux with Python 3.10+ and a C compiler. Use trusted
absolute executables. The runner replaces a separate `{input}` argument
with the same absolute path in both commands. Set tool-specific single-worker
options and pin to an allowed core or allocation as appropriate.

```bash
python3 scripts/benchmark_targets.py list
python3 scripts/test_benchmark_targets.py
python3 scripts/benchmark_targets.py cpu ufasta-fast \\
  tools/cdhit-fast/tests/data/prot600.fa /tmp/ufasta-pairs.json \\
  --baseline '["/path/to/ufasta-fast","sizes","-H","-i","{input}"]' \\
  --candidate '["/path/to/stream-asm","-H","-i","{input}"]' --cycles 8
python3 scripts/benchmark_targets.py score /tmp/ufasta-pairs.json
```

Every cycle runs AB then BA after one warm-up per command. The Linux probe
times fork through exit, including program startup, I/O and computation.
It records wait4 peak RSS outside the Python parent. Output comparison and
hashing are outside timing. Only use this runner for one stable input file
and commands writing all result files beneath their working directory.
Use the same relative output names. Each invocation gets a fresh directory.
Do not use a shell, child-process pipeline, GPU command, or persistent
service with this CPU probe. The report is created exclusively. Exit zero
requires an improvement. The verdict is evidence for review, with no
automatic promotion.

## Other native harnesses and accelerators

Use the tool's own paired harness for multiple inputs, process trees or
GPU runs. Measure the whole workload, including workers, and retain raw
evidence. The score command validates the supplied measurements and hashes.
It cannot attest to the measurement source. Generate a report like the CPU
runner's JSON and include the following fields.

- Set `tool` to a published name, `device` to `cpu` or `gpu` and
  `workload_sha256` to the lowercase SHA-256 of a stable input or manifest.
  For multi-file and GPU workloads include all inputs and the matched run
  settings in that manifest.
- Each entry of `pairs` has `first` alternating between `baseline` and
  `candidate`, starting with baseline. Both keys also hold run records.
- Each record carries the same `workload_sha256`, integer `status` zero,
  positive integer `wall_ns` and `peak_rss_bytes`, plus positive integer
  `peak_vram_bytes` on GPU. Measure peak usage through completion with
  the same accounting on both sides. Keep per-device data for multi-GPU
  runs. Never substitute reserved capacity for measured usage.
- `outputs` maps `stdout`, `stderr` and every `files/<relative path>` to
  the lowercase SHA-256 of the entire byte stream, including empty streams.
  Verify that the harness enumerates every expected result.
