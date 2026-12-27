# cpfast and mvfast

Parallel file transfers for Linux. Use local paths for mounted storage and `[user@]host:path` for direct transfers to or from another node. Both commands share one native executable. They never install aliases for `cp` or `mv`.

## Build

From the checkout root, with GNU Make, g++ 9 or newer, Linux/glibc with `renameat2` and `copy_file_range`, and the OpenSSL headers and static libcrypto archive (Debian's `libssl-dev`).

```sh
./scripts/build_all.sh cpfast                 # both commands in dist/bin
make -C tools/cpfast install                 # both commands in ~/.local/bin
make -C tools/cpfast test                    # Python 3, no cluster required
```

The single-tool installer also accepts `cpfast` or `mvfast` and builds both from source. These utilities are opt-in and separate from the scientific tool catalog.

## Transfer

```sh
cpfast --stats -j 4 archive.tar /var/tmp/
cpfast --stats -r results node-b:/var/tmp/
cpfast --stats --verify node-b:/var/tmp/archive.tar ./archive-copy.tar
mvfast --stats -j 4 /var/tmp/run-01 node-b:/var/tmp/run-01
```

For SSH, install the same build on both machines. Check `ssh -T node-b 'command -v cpfast'` from the initiating node. Use an SSH alias for ports, jump hosts or IPv6. The destination directory must already exist when its name ends in a slash. An existing directory receives the source basename. To copy a single local filename containing a colon, prefix it with `./`.

- **One named source and one destination.** Add `-r` for directory copies. Moves include directories automatically. Symlinks are recreated as links. Existing trees are never merged. The default refuses overwrites. Use `-f` only to replace a regular file with another regular file.
- **Concurrency.** `-j N` sets a limit of 1–64 workers. The default uses up to four. Files over 8 MiB are split into disjoint 8 MiB ranges. Workers balance smaller files by size and stream them without a per-file network round trip. Each worker uses a 1 MiB payload buffer. Metadata memory scales with the number of entries and ranges.
- **Local I/O.** Copies try kernel-assisted `copy_file_range` and fall back to positional reads and writes. A local move tries a single rename first. A successful rename keeps the inode and performs no data transfer.
- **SSH.** Each worker uses one independent noninteractive OpenSSH connection with the fixed command `cpfast --serve`. Paths travel in length-prefixed messages. Use a single stable host, with noninteractive authentication and normal host-key verification. Additional sessions must match the initial node's Linux boot ID. Use `-j 1` for a load-balanced alias or a node without readable boot ID. By default transfers below 32 MiB use one SSH connection, except for synced trees of at least 128 entries.
- **Verification.** Add `--verify` to check staged file contents against the source with SHA-256 per block and `--sync` to sync files and directories. Readback can hit the page cache. Both options are mandatory and automatic for moves that require copying. `--stats` reports actual workers, elapsed time and logical MiB/s.

## Failure behavior and scope

Transfers stage a new file or tree in a private directory under the destination parent, check source identity and size, then publish by rename. The default requires filesystem support for atomic no-replace rename. A copied move waits for destination publication and sync before authorizing removal. It checks the source again, unlinks only recorded entries, and uses `rmdir` for directories.

Use stable, trusted directories and quiescent input. This is not a distributed transaction. Concurrent writers can race final checks. A failure before publication keeps the source. A disconnect after publication can leave two copies or an uncertain cleanup result. An error during cleanup can leave part of the original tree. Check both endpoints before retrying. A killed process may leave a private `.cpfast-*` directory. No resume, glob expansion, remote-to-remote mode or automatic cleanup of old stages is provided.

Copies retain ordinary permission bits and modification times. The receiving account owns new files. UID/GID, ACLs, extended attributes, special bits, hard-link relationships and sparse layout are outside copy scope. Copied moves reject detectable extended attributes, non-directory hard links, special mode bits, nested device changes and unsupported file types. Keep mount points out of transfer trees. Use ordinary data files, directories and symlinks.

## Reproduce the benchmark

```sh
# Local testing across two different filesystems
python3 tools/cpfast/benchmark.py --source-parent /var/tmp --dest-parent /dev/shm \
    --mib 128 --files 1024 --jobs 1 4 8 --repeat 3

# Run on node A. Use node-local storage at both ends.
python3 tools/cpfast/benchmark.py --host node-b --source-parent /var/tmp \
    --dest-parent /var/tmp --mib 1024 --files 4096 --jobs 1 4 8 --repeat 5
```

The harness needs Python 3 on both nodes and an SFTP-capable OpenSSH installation for the `scp` baseline. Use `--bin-dir dist/bin` to select installed binaries. The harness uses temporary fixtures, randomizes command order, and reports warm-cache median wall time including startup. It checks SHA-256 over relative paths, types, sizes and bytes outside the timed interval, and checks whether the source remains. The timed `mvfast` operation includes its own mandatory verification and sync.

### Single-machine OpenSSH check

Linux x86-64, SSH over loopback, ext4 at both ends. Median of three pushes per command. Both endpoints shared CPU and storage. Measure the actual node pair before choosing a worker count.

| Command | 256 MiB | 512 × 4 KiB |
| --- | ---: | ---: |
| `scp` | 2.1119 s | 0.6414 s |
| `cpfast -j 1` | 1.4748 s | 0.1443 s |
| `cpfast -j 4` | 1.1465 s | 0.2241 s |
| `mvfast -j 1` | 1.9743 s | 0.9474 s |
| `mvfast -j 4` | 1.5661 s | 0.5023 s |

For local ext4 to tmpfs, the 128 MiB transfer with four workers took 0.0997 s for `cpfast` and 0.2544 s for `mvfast`. System `cp` and `mv` took 0.1593 s and 0.1266 s. Local timings varied substantially between runs. Verification and sync can make copied moves slower.

## License

MIT for this tool. The build links SHA-256 from the installed OpenSSL libcrypto archive. Follow the [OpenSSL license](https://openssl-library.org/source/license/) for the linked version when redistributing binaries.
