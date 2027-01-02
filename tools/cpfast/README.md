# cpfast, mvfast and scpfast

Three optional Linux commands share one binary. On a network filesystem mounted on the current node, both endpoints are ordinary paths. Use `cpfast` for copies and `mvfast` for moves. Only `scpfast` connects over SSH.

## Build

The tool needs Linux/glibc with `renameat2` and `copy_file_range`, GNU Make, g++ 9 or newer, OpenSSL headers and static libcrypto (Debian's `libssl-dev`).

```sh
./scripts/build_all.sh cpfast                 # all three commands in dist/bin
make -C tools/cpfast install                 # all three commands in ~/.local/bin
make -C tools/cpfast test                    # Python 3, no cluster required
```

The installer accepts any of the three names and builds all three from source. They are separate from the scientific catalog. The system commands stay unchanged.

## Copy and move on mounted storage

```sh
cpfast --stats -j 8 --stripe-mib 8 archive.tar /mnt/shared/
cpfast --stats -r --verify -j 4 results /mnt/shared/
mvfast --stats -j 4 /var/tmp/run-01 /mnt/shared/run-01
```

- Use one named source and one destination. An existing directory receives the source basename. A destination ending in a slash must already be a directory. Prefix a local filename containing a colon with `./`.
- Pass `-r` for directory copies. Moves include directories automatically. Symlinks are recreated as links. Existing trees are never merged. The default refuses overwrites. Use `-f` only to replace a regular file with another regular file.
- Set `-j N` to limit parallel workers to 1–64. The default uses up to four. Workers claim disjoint ranges dynamically, so a busy server or slow range need not block the rest. The plan holds one range index per file. Each worker uses at most one 1 MiB payload buffer. Tune `--stripe-mib` from 1 to 256 MiB, default 8 MiB. A range smaller than an entire file allows concurrent work on that file. Tiny files are independent tasks.
- Copies try the kernel's `copy_file_range`, which can offload copies where supported. They fall back to positional reads and writes. Compare `--buffered` where native copy offload performs poorly. `--verify` implies positional I/O.
- A same-filesystem move first tries an atomic rename, preserving the inode with no data transfer. A cross-filesystem move automatically enables `--verify` (SHA-256 per block with staged readback) and `--sync` (files and directories). Readback may hit the page cache. These flags are optional for copies. `--stats` reports workers, elapsed time and logical MiB/s, or the rename path.

## Mounts without no-replace rename

Try the default first. If `renameat2(RENAME_NOREPLACE)` returns `EINVAL`, `EOPNOTSUPP` or `ENOSYS`, a regular file can still be published atomically by hard-linking its private stage to the final name. This requires hard-link support and refuses any existing entry. A file move with that limitation takes the verified, synced copy path even on one filesystem. Allow space for a second copy. The same metadata limits as for cross-filesystem moves apply. A top-level symlink still requires no-replace rename. An I/O error or collision stops the operation.

Directory fallback is **off by default**. On a mount lacking no-replace rename, pass `--reserve-dir` to a local command only when you have exclusive control of the destination parent throughout the operation. The example below copies into an existing private directory.

```sh
cpfast -r --reserve-dir results /mnt/shared/private/
```

The fallback reserves the final name using an exclusive `mkdir`, pins the directory, checks its identity and renames over the empty placeholder. Only an unchanged, empty reservation is eligible for cleanup on failure. The empty name is briefly visible and can survive termination or a failed identity check. Inspect it before retrying. POSIX rename has no atomic identity condition, so another writer replacing the placeholder between the check and rename could lose an empty directory. Do not opt in for a shared writable parent. The option never enables directory merges or allows replacing an existing reservation.

## Direct SSH transfers

```sh
scpfast --stats -r results node-b:/var/tmp/
scpfast --stats --verify node-b:/var/tmp/archive.tar ./archive-copy.tar
scpfast --move --stats -j 4 /var/tmp/run-01 node-b:/var/tmp/run-01
```

One endpoint must be `[user@]host:path`. Install the same build at both ends and check `ssh -T node-b 'command -v scpfast'`. The previous combined command is split. Remote copies use `scpfast`, remote moves explicitly use `scpfast --move`. The latter retains source validation, verification, sync and commit confirmation.

Each worker uses one noninteractive OpenSSH session with the fixed command `scpfast --serve`. Paths travel in length-prefixed messages. Use a single stable host with normal host-key verification. Additional sessions must match the initial node's Linux boot ID. Use `-j 1` for a load-balanced alias or a node without readable boot ID. By default transfers below 32 MiB use one SSH connection, except for synced trees of at least 128 entries. The wire protocol keeps fixed 8 MiB ranges and precomputed lanes.

## Failure behavior and scope

Transfers stage a new file or tree in a private directory under the destination parent, check source identity and size, then publish the staged result using the rules above. A copied move waits for destination publication and sync before authorizing removal. It checks the source again, unlinks only recorded entries, and uses `rmdir` for directories.

Use stable, trusted directories and quiescent input. This is not a distributed transaction. Concurrent writers can race final checks. A failure before publication keeps the source. A disconnect after publication can leave two copies or an uncertain cleanup result. An error during cleanup can leave part of the original tree. Check both endpoints before retrying. A killed process may leave a private `.cpfast-*` directory. No resume, glob expansion, remote-to-remote mode or automatic cleanup of old stages is provided.

Copies retain ordinary permission bits and modification times. The receiving account owns new files. UID/GID, ACLs, extended attributes, special bits, hard-link relationships and sparse layout are outside copy scope. Copied moves reject detectable extended attributes, non-directory hard links, special mode bits, nested device changes and unsupported file types. Keep mount points out of transfer trees. Use ordinary data files, directories and symlinks.

## Compare against system commands

Use writable scratch parents. For mounted storage, point `--dest-parent` at the mount, without `--host`. Compare same-filesystem renames separately. A same-filesystem rename measures metadata latency only.

```sh
python3 tools/cpfast/benchmark.py --bin-dir dist/bin --source-parent /var/tmp \
    --dest-parent /mnt/shared --mib 1024 --files 4096 --jobs 1 4 8 16 \
    --repeat 5 --stripe-mib 8 --json mounted.json

# Add a reviewed Bash script that accepts SOURCE DEST for a single file
python3 tools/cpfast/benchmark.py --bin-dir dist/bin --source-parent /var/tmp \
    --dest-parent /mnt/shared --mib 1024 --files 0 --jobs 4 8 --repeat 5 \
    --fastcp "$HOME/bin/fastcp.sh" --json script-comparison.json

# Compare a trusted two-argument executable. Keep its original symlink name.
python3 tools/cpfast/benchmark.py --bin-dir dist/bin --source-parent /var/tmp \
    --dest-parent /mnt/shared --mib 1024 --files 4096 --jobs 4 8 --repeat 5 \
    --reserve-dir --fastcp-exec "$HOME/bin/fastcp" --json program-comparison.json

# Optional direct SSH comparison, separate from mounted storage
python3 tools/cpfast/benchmark.py --bin-dir dist/bin --host node-b \
    --source-parent /var/tmp --dest-parent /var/tmp --jobs 1 4 8 --repeat 5
```

The mounted benchmark runs system `cp` and `mv` against their matching counterparts. Choose either `--fastcp` for a Bash script or `--fastcp-exec` for an executable. The latter preserves the invocation name for programs which select a mode by name. Add `--fastcp-tree` only if the comparator accepts a directory source with two plain arguments. A missing comparator is an error. The benchmark passes `--reserve-dir` only for mounted trees inside its own private temporary directories, when requested. A move comparison between a rename and a copy has no speed ratio (JSON `null`). SSH mode compares `scp` with `scpfast` and requires Python 3 on both nodes and an SFTP-capable OpenSSH installation.

Fixtures use private temporary directories. The harness randomizes command order and records warm-cache median wall time including startup. Optional JSON preserves individual trials. Outside the timed interval, every run checks SHA-256 over relative paths, types, sizes and bytes, and verifies source retention or removal. For moves across filesystems, the timed `mvfast` operation includes its own mandatory verification and sync. No global cache flushes. Sweep stripe size and worker count on the actual mount. Both native offload and client caching can affect reported throughput.

See [cross-node qualification](QUALIFICATION.md) for a plan-only default, push and pull controls, adaptive stream trials and a copy-only checkpoint recovery experiment.

## License

MIT for this tool. The build links SHA-256 from the installed OpenSSL libcrypto archive. Follow the [OpenSSL license](https://openssl-library.org/source/license/) for the linked version when redistributing binaries.
