# Assembly score alternatives

This is a drop-in score-only experiment for both standalone prefilters. Use the same search.o with every score object. The baseline uses the original score object from #78. Reuse an independent reference and compare every generated TSV with cmp before reporting paired wall times.

From experiments/asm-search, build both variants of the application in a fresh directory as follows.

```bash
set -eu
make OUT="$PWD/build" all
python3 -B check_fastscore.py
for k in 0 1 2 3 4
do
    dir="$PWD/build/kernel-$k"
    mkdir "$dir"
    as --64 --fatal-warnings --defsym KNOB="$k" fastscore.s -o "$dir/score.o"
    ld -static -z noexecstack -o "$dir/mmseqs-ungapped" build/aa.o "$dir/score.o"
    ld -static -z noexecstack -o "$dir/foldseek-ungapped" build/ss.o "$dir/score.o"
done
```

| KNOB | Register-resident query limit | Fused rows for longer queries | Early saturation check |
|---|---:|---:|---|
| 0 | 320 | 1 | No |
| 1 | 320 | 2 | Yes |
| 2 | 128 | 2 | No |
| 3 | 320 | 4 | No |
| 4 | 256 | 4 | Yes |

All variants share the short-query path. Use inputs spanning the cutovers when selecting a variant. For lengths 32 through the limit, DP state stays in YMM registers, with one overlap vector to avoid reads outside the profile. For longer queries the fused paths advance several target rows along each independent diagonal. The maximum includes every intermediate row and both edges. A cap exit still validates the remaining target bytes. Query length and target length can be zero. Otherwise the profile must contain 21 complete rows and the target codes must be 0 through 20. Linux x86-64 System V and AVX2 are required.

The return value retains the existing ABI. Scratch memory of query length plus one must be writable and private to a worker. Its contents after return are unspecified. Any caller that needs the final DP state must continue using the original code. These kernels change only the score function and make no claim of end-to-end equivalence.

The test harness builds temporary shared objects for ctypes in its own temporary directory. It compares all five score functions to a scalar diagonal scan using guard pages on both sides, read-only profiles and targets, and poisoned work buffers. Test code is never linked to the standalone programs.
