# Performance screening

Use a trusted checkout outside either candidate's writable worktree. Run
`python3 -B assurance/fastgz/paired.py --self-test` for real GNU gzip A/A,
or give `--baseline OLD --candidate NEW --threads 4` for fastgz compression.
The 12 alternating AB/BA pairs charge process startup and all pipe I/O.
Output must decompress to the original bytes. A positive screen requires
at least 11/12 ratios above 1.03, both order medians at least 1.03, pooled
speedup at least 1.05 and at most 1% size growth in every pair. These pilot
limits assume independent pairs. Archive the JSON with the host and build
description. Exit 2 withholds the claim.

Use `--mode multi` or `--mode bgzf` to test parallel decompression. Each
pair reads the same named file with 128 members carrying 2 MiB of synthetic
data. Both outputs must match the independent reference byte for byte.
Each arm includes file reads, CLI startup and stdout capture. The warm-up,
fixture generation and correctness checks are untimed.

CI records timings against the pull request base when dependencies match.
Shared runner measurements are diagnostic. They cannot qualify a release.
Confirm performance on a quiet machine with a representative workload.
