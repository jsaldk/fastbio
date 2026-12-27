# Assembly text parity across FastBio

All 127 sites matched the [earlier synthetic screen](../../blood/text/README.md) at both fixture sizes. All 254 input and output digest pairs matched the earlier receipts. These are isolated operations, with **no whole applications run**.

| Operation | Sites |
|---|---:|
| Rust trim | 102 |
| Rust trim start | 3 |
| Rust ASCII lowercase | 6 |
| Rust lossy UTF-8 | 5 |
| Python strip | 11 |

All 6,242,304 field checks ran in handwritten assembly, including 30 malformed and 10 valid non-ASCII UTF-8 fields. No site needed a host fallback. The 16,384-field and 32,768-field sets overlap.

[fields.S](fields.S) exposes the Linux System V function `size_t fb_field(const unsigned char *src, size_t n, unsigned char *dst, unsigned op)`. Supply non-overlapping buffers. Operations 0–5 are trim, trim start, trim end, ASCII lowercase, lossy UTF-8 conversion and Python strip. For operation 4, reserve **3 × n** writable bytes without overflow. For other operations, reserve n bytes. The function returns an exact byte count with no terminator. Trim, strip and lowercase support ASCII only. Out-of-scope input and unknown operations return SIZE_MAX before writing.

The 167,120 separate edge checks include all six operations and 165,536 extra UTF-8 cases covering all two-byte strings and deterministic random data. The harness checks output boundaries with canaries. A Python call per field would distort the timing, so this is a correctness experiment only.

## Reproduce

From this directory use Python 3.10+ and a GNU-compatible C compiler on Linux x86-64. The reference checkout is [262b2dc](https://github.com/jsaldk/fastbio/tree/262b2dca8e17850554d390925573c661264e8fc5). Fixture generation and expected bytes come from the sibling [screen.py](../../blood/text/screen.py).

```sh
tmp=$(mktemp -d)
python3 -B check.py /path/to/fastbio "$tmp/replay.json"
cmp results.json "$tmp/replay.json"
```

The optional `--receipts first.json second.json` argument checks each trial's field count and SHA-256 digests against the two earlier screen outputs, in ascending size order. The [retained results](results.json) include both digest pairs for each site.
