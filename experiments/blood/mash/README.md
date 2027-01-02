# Does a special case rescue Mash?

**Keep the existing formatter.** All four hybrid implementations reproduced every reference byte. None passed the [same threshold](../decimal/README.md) in both runs. Preserving the original branch for values under ten largely recovered the single-digit loss, but its 0.94× result still missed the 0.95× floor.

Each cell shows the two within-round median speedups against Mash's original `push_u32`. The mixed values compare favorably, but the single-digit case matters for this helper.

| Variant | Single | Mixed |
|---|---:|---:|
| Original branch, then packed | 0.938 / 0.935 | 1.506 / 1.534 |
| Forced wrapper inlining | 0.616 / 0.611 | 1.469 / 1.485 |
| Separate packed call | 0.943 / 0.959 | 1.433 / 1.341 |
| Specialized 32-bit split | 1.054 / 0.947 | 1.453 / 1.516 |

This isolated follow-up uses the same Rust original, two-digit control, five 262,144-value inputs, CPU 4 and compiler flags as the main experiment. Each variant ran twice for 41 paired rounds each. The two runs share the same executable. Near-threshold differences may reflect code layout and timing noise. The first hybrid was 1.141× and 1.158× faster than the two-digit control on mixed values. The [raw samples](results.json) include all five input distributions for all four candidates.

Run from this directory next to `decimal/` and `ufasta/`. Choose an allowed CPU.

```sh
tmp=$(mktemp -d)
for v in guard forced separate u32
do
  python3 -B hybrid.py /path/to/fastbio "$tmp/$v" --cpu 4 --variant "$v"
done
```
