# Profile-guided variant trials

Run prebuilt FastBio variants on one Linux node with Python 3.10+ and local inputs. Use an approved baseline for each tool, workload and backend. Keep the executable names, CPU allocation, inputs, flags, thread count and environment fixed. Pass every candidate explicitly. Nothing is built, downloaded, installed or promoted.

For example, compare two builds of the same command using a local deterministic fixture. Substitute the absolute paths for your checkout and use a **new** report name each time.

```bash
python3 scripts/diagnostics/profile_trials.py \
  --tool mmseqs-fast --out trial.json --file results.m8 \
  --baseline /builds/control/mmseqs-fast \
  --candidate a=/builds/a/mmseqs-fast --candidate b=/builds/b/mmseqs-fast \
  --pairs 8 --timeout 120 --budget 1800 --perf -- \
  easy-linsearch /fixtures/query.fa /fixtures/target.fa results.m8 tmp --threads 1
```

- The command after `--` is the shared argument vector. Use absolute paths for immutable inputs and relative paths for outputs. Each run gets a new temporary working directory. Supply trusted programs and arguments only. This is process isolation for clean output files, not a sandbox. Keep reports local because they include arguments and hashes.
- Without `--file`, stdout is checked. Repeat `--file` for each output that must match. Undeclared files and stderr are ignored. Missing files, links and empty results fail. Opt into empty results with `--allow-empty` only when expected. There is no implicit sorting or tolerance. A changed row order fails the gate. Use a reviewed deterministic wrapper for tools that require normalization. For interpreters and wrappers, the reported size and executable hash describe only the supplied file.
- Every run, including warmup and counter passes, must match the initial baseline SHA-256 for each output. Use a separately validated baseline. For example, fast-to-fast parity cannot establish whether the five historical upstream MMseqs discrepancies were resolved.
- The default is one untimed warmup pair followed by eight alternating AB/BA pairs per variant. Use `--warmups 0` to skip warmups. The timeout applies to each process group in seconds. The shared budget caps process launches and runtimes. Hashing and cleanup can extend elapsed time. The report retains individual wall times, peak process RSS in KiB from Linux wait4, and binary sizes. RSS is not a sum over a process tree or a measure of GPU memory.
- Each timed sample records elapsed `*_ms`, `*_user_ms`, `*_system_ms` and `*_effective_cores`. The latter equals total CPU time divided by wall time. Linux `wait4` includes the leader's threads and children it waited for. Summary rows give median times and the ratio of summed CPU to summed wall time across all measured pairs for each build. Only wall times affect speedup. For example, 600 ms of CPU over 200 ms elapsed means three cores on average. This cannot identify the serial stage or explain a single CPU snapshot.
- `inherited_affinity` lists the logical CPUs available to the launcher when known. `affinity_cpus` counts them. A cgroup quota, a tool's own affinity changes or contention may further restrict execution.
- Use foreground tools and wrappers that wait for every worker. The Linux runner temporarily acts as a child subreaper. When a leader exits, the runner kills and reaps surviving workers in its process group before reading results or starting another trial. Unjoined workers invalidate even a successful exit. Programs that daemonize or move workers into another process group are unsupported.
- A candidate must win at least 75% of pairs, improve the median in both orders, and reach a median paired speedup of `--min-speedup` (default 1.05). The fastest qualifying median wins. A null winner is valid. These are screening thresholds, not a significance test. Exit 1 means at least one failure or incomplete comparison. Reject incomplete campaigns before promotion. An unstable baseline invalidates every winner.
- `--perf` collects host cycles, instructions and cache misses in separate, parity-checked passes. Unavailable events have no numeric value. The report computes instructions per cycle (IPC) and cache misses per thousand instructions (MPKI) when available. For trials without a win, it flags the first increase over 10% in instruction count, MPKI or peak RSS for investigation. Treat this single counter pass as a profiling hint. Rebuild the proposed variant separately and pass it to the next round. Recheck a winning build on held-out workloads and across backends before adoption.

Run the fixture tests with `python3 -m unittest discover -s scripts/diagnostics -p test_profile_trials.py`.
