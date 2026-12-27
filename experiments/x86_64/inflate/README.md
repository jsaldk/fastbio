# Handwritten gzip decoder for Linux x86-64

`inflate.S` is a complete, freestanding decoder for a bounded input profile. It uses GNU assembly, Linux system calls and no runtime or external codec. It accepts a single stable regular file and writes the decoded bytes to stdout. It handles concatenated members, optional fields, stored blocks, fixed Huffman blocks and dynamic Huffman blocks. It builds canonical decode tables at runtime and checks each member's CRC-32 and ISIZE. Backreferences can overlap but cannot precede the current member.

**Keep fastgz for performance.** On seven synthetic workloads the median of per-workload throughput ratios was **0.628×** the original single-worker fastgz. The linked standalone ELF occupied 10,680 bytes, including 1,972 bytes of executable code.

## Results

All seven outputs matched FastBio [262b2dc](https://github.com/jsaldk/fastbio/commit/262b2dca8e17850554d390925573c661264e8fc5) with both `fastgz -dc` and `fastgz -dc -p 1`, GNU gzip and Python gzip. Times below are medians in milliseconds for a single logical CPU.

| Input | fastgz -p 1 | Assembly | Speedup |
|---|---:|---:|---:|
| Stored binary | 2.79 | 4.23 | 0.657× |
| Fixed text | 3.30 | 9.42 | 0.334× |
| Dynamic logs | 6.16 | 8.91 | 0.680× |
| fastgz repeated text | 2.71 | 8.90 | 0.310× |
| fastgz logs | 6.10 | 9.09 | 0.673× |
| fastgz random bytes | 14.69 | 23.65 | 0.628× |
| fastgz BGZF | 2.77 | 8.18 | 0.334× |

The driver pins one AMD EPYC 9V74 logical CPU and shuffles command order each round. The 15 measured rounds follow two warmups. Each timing covers process startup, warm input, checksums and writing to /dev/null. Speedups use median paired time ratios. The benchmark includes allocation and page faults from buffering the output. See `results.json` for hashes and raw samples.

## Scope and limits

Up to 128 MiB of compressed input, 256 MiB of combined output and 8,192 DEFLATE blocks across all members. The program maps its input and reserves 256 MiB of virtual output space. It validates every member before starting any write. The file must remain unchanged during decoding.

Exit 0 indicates success. Exit 1 indicates malformed, truncated or checksum-invalid input. Exit 64 covers usage, unsupported file types and size or block limits. Exit 74 indicates an open, stat, mapping or write error. Closed pipes can deliver SIGPIPE. The program emits no diagnostic text. It rejects trailing junk, verifies optional header CRCs and treats BGZF metadata as a generic gzip extra field. It does not validate BGZF indexing, read from stdin or compress files. Error behavior differs from the streaming fastgz CLI, which may have written a prefix before a failure.

## Replay

Run from this directory on Linux x86-64 using GNU binutils, Python 3 and gzip. Set `fastgz` to the release binary from the pinned checkout and choose an available CPU.

```sh
set -eu
fastgz=/path/to/fastgz
tmp=$(mktemp -d)
as --64 inflate.S -o "$tmp/inflate.o"
ld -o "$tmp/inflate" "$tmp/inflate.o"
python3 check.py "$tmp/inflate" "$fastgz" --cpu 2 --limits
python3 bench.py "$tmp/inflate" "$fastgz" --cpu 2
```

The recorded suite passed 900 checks. These include 235 valid outputs matched with fastgz and Python, 655 malformed or truncated streams rejected with empty output, four I/O and usage checks, and six exact and over-limit checks. Omit `--limits` to skip the large resource tests. The suite exercises this input profile and does not establish full gzip conformance.
