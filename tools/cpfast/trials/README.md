# Three regular-file implementations

[Raw samples](three-52135486530.json) · [Test and benchmark log](https://github.com/jsaldk/fastbio/actions/runs/52135486530/job/161211956435) · [Reproduce](../blood/README.md)

On one Intel Xeon Platinum 8573C Linux runner, the new Rust control had
the lowest median in all eight cases. Rust won 87 of 96 rounds, standalone
Blood 6 and the Rust port of Blood's range and buffer choices 3. Each
program passed 14 safety tests. All 288 timed invocations passed the
content, metadata, stream and source checks.

## Median wall time in milliseconds

| Operation | MiB | Workers | Rust | Blood | Rust port |
|---|---:|---:|---:|---:|---:|
| cp | 64 | 1 | 23.12 | 23.76 | 24.37 |
| cp | 64 | 4 | 24.41 | 27.08 | 26.75 |
| mv | 64 | 1 | 106.59 | 108.93 | 110.15 |
| mv | 64 | 4 | 42.16 | 44.08 | 42.67 |
| cp | 256 | 1 | 94.68 | 97.21 | 98.43 |
| cp | 256 | 4 | 93.57 | 99.30 | 99.08 |
| mv | 256 | 1 | 424.77 | 434.15 | 438.23 |
| mv | 256 | 4 | 158.02 | 164.18 | 162.54 |

The harness shuffled the six orders twice for each case. Times include
process launch. The source was warm on the runner's root filesystem and
the destination was tmpfs. Moves included readback and sync. This run
used synthetic files and did not measure network storage or SSH. None
of these experiments changes the installed C++ commands.
