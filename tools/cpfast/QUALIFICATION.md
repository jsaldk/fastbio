# Cross-node SSH qualification

The 27 December loopback results at `9b9be9b` were **1.84× vs scp for 256 MiB** and
**4.45× for small files**. Those historical observations do not establish network
throughput. At PR #62 head `e0dce22`, the SSH program is `scpfast`. Mounted
`cpfast` and `mvfast` keep their existing benchmark and safety tests.

## Prepare two non-Puma nodes

Use two approved, distinct Linux nodes with fixed SSH names, private writable
scratch, Python 3.9+, GNU tar, rsync, GNU stat and OpenSSH with SFTP. Both need
the **same binary**. Use an existing shared build visible in the peer's
noninteractive PATH as `scpfast`. Check host keys through the normal site process.
Use trusted, quiescent parents with enough room for both fixtures and copies.
The optional recovery experiment needs directory fsync and renameat2 with
RENAME_NOREPLACE. A missing dependency, unsupported operation or failed check
aborts the run. No fallback to a weaker publication method.

From the patched repository root, build, test and inspect a plan offline.

```bash
make -C tools/cpfast test
python3 tools/cpfast/benchmark.py qualify --host node-b \
    --storage local /var/tmp /var/tmp --cache warm evict-hint --resume
```

The plan does no SSH or fixture I/O. It describes 16 cells, 832 ordinary
copy trials including calibration and 20 recovery trials. For a second storage
pair, append another `--storage LABEL LOCAL_PARENT PEER_PARENT`. Labels describe
the operator's intended media. The report also records filesystem type, device,
path, host, boot ID and binary hash for each endpoint. Check mount provenance
before interpreting results. Shared paths can expose both machines to the
same backing cache.

## Native commands for later use

Use an existing allocation outside Puma or request two approved nodes using
site-specific values. The following example assumes a shared checkout and
the site's permission to SSH between allocated nodes. Set A, B and PARTITION
to approved values first. Never send these commands to a login node as a
workload. An allocation shell can stay on the login host, so use srun for
the driver.

```bash
: "${A:?driver node}" "${B:?peer node}" "${PARTITION:?non-Puma CPU partition}"
export A B PARTITION
salloc --partition="$PARTITION" --nodes=2 --nodelist="$A,$B" \
    --ntasks-per-node=1 --cpus-per-task=8 --time=04:00:00
```

In that allocation, run a small test before the full matrix. Both commands
below **use real SSH**. Choose new JSON paths for each run. Adjust the wall
time to the site's measured rate and SSH startup cost.

```bash
driver=(srun -N1 -n1 -w "$A" python3 tools/cpfast/benchmark.py qualify --host "$B")
"${driver[@]}" --storage local /var/tmp /var/tmp \
    --direction push pull --jobs 1 2 --pilots 1 --repeat 1 \
    --mib 8 --files 16 --structures 8 --checkpoint-mib 8 --shards 4 \
    --resume --json smoke.json --execute
```

Set SHARED to a private, approved scratch directory mounted on both hosts.
Omit that storage pair if unavailable. Confirm the peer PATH and local
build agree. For one local and one mounted pair, the full sweep moves
roughly 600 GiB of logical payload with the settings below.

```bash
: "${SHARED:?approved scratch directory}"
matrix=(--storage local /var/tmp /var/tmp --storage mounted "$SHARED" "$SHARED"
        --direction push pull --cache warm evict-hint
        --mib 256 --files 1024 --checkpoint-mib 1024 --shards 4 --structures 512
        --jobs 1 2 4 8 --pilots 3 --repeat 5 --resume)
python3 tools/cpfast/benchmark.py qualify --host "$B" "${matrix[@]}"
"${driver[@]}" "${matrix[@]}" --json native.json --execute
```

The harness rejects Puma names, identical boot IDs and mismatched builds.
These checks cannot establish site authorization or physical separation of
VMs. Confirm both hosts independently. No move, overwrite or user-input
dataset option exists in this mode. Private scratch is cleaned on handled
errors. After a kill or connection loss, inspect both ends for orphaned
`cpfast-q-*` directories. Never reuse arbitrary old stages.

## Reading the evidence

- Each cell fixes storage pair, direction, workload and source-cache treatment.
  Source generation happens on the sender. File and small-tree cases use the
  original generator. Checkpoints are equal deterministic shards, sized in
  total MiB. Structure counts refer to nested pairs of variable-size CIF and
  JSON proxies. These are synthetic bytes, not parseable models or structures.
  Set a count to zero to skip it.
- Timed commands include startup and exit, with a new destination each time.
  The controls use scp, ordinary rsync over SSH into an absent target and
  uncompressed tar through one SSH pipe. Both pipe exits must succeed. Use
  a stable SSH configuration without compression. No persistent control
  socket is shared. These are fresh copies, not delta updates.
- Every trial checks SHA-256 over relative names, types, lengths and all bytes,
  including empty directories. It rejects extra entries, symlinks, missing or
  altered inputs, and destination mismatch. Scope excludes ownership, ACLs
  and timestamps. Independent checks and fixture setup are outside copy timing.
  Warm reads the source immediately beforehand. Evict-hint follows that read
  with per-file fsync and POSIX_FADV_DONTNEED. This is advisory, never a proven
  cold cache. There is no global flush.
- Calibration shuffles the requested job counts in each pilot round. The
  adaptive arm locks the smallest count within 5% of the fastest pilot median
  for that cell. Fresh randomized rounds time **all** fixed counts, adaptive
  and controls. Jobs are requested limits. A small input can use fewer lanes.
  JSON retains raw wall seconds, pilot copy cost, selected jobs, median seconds,
  logical MiB/s, files/s and control median divided by arm median. Values over
  one favor the arm. Include pilot cost for one-off decisions. Never pool
  across cells or report a tuning result as a held-out speedup.
- Optional recovery is a separate warm checkpoint experiment. Each randomized
  pair stops after half the shards (rounded down), then either restarts from
  scratch or reopens the private stage and skips only hash-verified completed
  shards. Unexpected, corrupt or linked shards abort. Each shard uses
  `scpfast --verify --sync`. The source is rechecked and the entire stage
  hashed, synced and published without replacement. Both ends are checked
  again. Compare retry and total seconds separately. Retry bytes count logical
  file payload, excluding protocol and verification overhead. Recovery timing
  includes validation, helper sessions and publication. This models a clean
  interruption at a shard boundary, not mid-file or crash recovery. Production
  commands, move cleanup and wire format are unchanged.
