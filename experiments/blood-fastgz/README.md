# fastgz single-worker experiments

This branch is based on the opt-in Rust input-reuse experiment in #57.
Everything below is for qualification on disposable fixtures. Installed
commands and defaults are unchanged.

## Reproduce

On Linux x86-64 use Blood 0.0.24, LLVM 18, Rust 2021, Python 3.11+,
libdeflate development files, and the locked crates in the offline Cargo
cache. Use a disposable checkout. The GitHub workflow builds the dependency
versions from pinned GitHub sources instead of a package registry.

```bash
cd experiments/blood-fastgz
bash build.sh
python3 -B compression.py --full > compression.log
python3 -B qualify.py --full > decode.log
```

For an approved non-Puma CPU allocation with those dependencies installed,
run this from the same directory on a shared experimental checkout. Supply
the permitted partition and an absolute path for the disposable log folder.

```bash
mkdir -p "$LOG_DIR"
sbatch --parsable --partition="$CPU_PARTITION" --nodes=1 --ntasks=1 --cpus-per-task=1 \
    --time=00:20:00 --mem=4G --output="$LOG_DIR/fastgz-%j.log" \
    --wrap='set -eu; bash build.sh; python3 -B compression.py --full; python3 -B qualify.py --full'
```

Use one isolated checkout per build. The timing scripts pin the parent and
children to one allowed CPU. Every timed call includes launch and output
capture. The compression tests use an 8192-byte pipe or a regular file. The
warm-up and each measured output must match stock bytes, stderr and status.
Raw paired nanoseconds and output digests are written as JSON lines. Each
three-arm case runs all six orders twice. Four-arm cases run all 24 orders.
Speedups are the medians of stock time divided by candidate time in each round.

## Scope

* `native -dc -p 1 INPUT.gz` and `native -t -p 1 INPUT.gz` use the Blood
  standard library for DEFLATE, CRC-32, buffers and mapping. `unpack` and
  the Rust backport `port` use libdeflate for raw inflate and CRC-32.
  Readers support concatenated members and BGZF. Require immutable regular
  files and at most 64 MiB uncompressed per member. Like the stock serial
  reader, these skip FHCRC and check the data CRC and ISIZE. Successful
  members may reach stdout before an error in a later member. Malformed
  probes compare rejection status and empty test output only. Diagnostic
  strings differ, so these trials establish no general error parity.
* `native-pack -c -p 1 -6 -b 1048576 FILE` uses Blood's DEFLATE. The
  separate `pack` program shares stock's Rust flate2/zlib-rs primitive
  through codec.rs. Blood owns the short-read loop, buffering, member
  splitting, CRC, trailers and BGZF EOF marker. `reused` is the Rust
  backport from #57. Use levels 1–9, block sizes in decimal bytes from
  1024 through 16777216, or up to 65280 with `--bgzf` immediately before
  FILE. A single dash reads stdin. The native encoder is included in
  the exact timed group only if it matches all generated stock streams.
  A valid round trip alone does not qualify.
* Use stock for file replacement, deletion, multiple targets, general CLI
  options, parallel workers, large individual members and production data.
  No results here establish cluster throughput.

## Observations

[Raw paired runs](results.json) · [Job log](https://github.com/jsaldk/fastbio/actions/runs/52139115715)

One GitHub runner, Intel Xeon 6973P-C, Blood 0.0.24, rustc 1.100.1.
All 120 valid decode commands matched across four programs. Each rejected
63 malformed test inputs. Both Rust configurations passed seven unit tests.
All 108 native Blood compressed streams decoded correctly. Only 36 matched
the stock encoding byte for byte, so this encoder was excluded from timing.
The shared-codec Blood program and Rust backport matched all 108 streams.

| Compression on synthetic logs | Blood + zlib-rs | Rust #57 |
|---|---:|---:|
| Level 1, 1 MiB, file | 1.014× | 1.025× |
| Level 1, 1 MiB, pipe | 1.683× | 1.631× |
| Level 1, 4 MiB, file | 1.095× | 1.055× |
| Level 1, 4 MiB, pipe | 4.895× | 4.799× |
| Level 6, BGZF, file | 0.897× | 1.014× |
| Level 6, BGZF, pipe | 1.016× | 1.043× |

The largest gain follows the short-read strategy. At 4 MiB over an 8 KiB
pipe the shared-codec Blood driver was only 1.014× as fast as the backport
on paired trials. The synthetic log input is 8 MiB + 17 bytes.

| Decode to stdout | Pure Blood | Blood + libdeflate | Rust port |
|---|---:|---:|---:|
| Single 8 MiB | 0.565× | 0.670× | 0.660× |
| Eight 1 MiB members | 0.970× | 1.015× | 0.993× |
| BGZF | 1.138× | 1.194× | 1.097× |
| Random bytes | 1.055× | 1.093× | 1.090× |

Each decode emits 8 MiB. The first three rows use a repeated 8192-byte
random block. Only the last row uses independent pseudorandom bytes.
Keep the stock path for single-member decoding. Larger real files and
end-to-end concurrency remain unqualified.
