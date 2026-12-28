# Assembly hit statistics

`stats.s` is a callable Linux x86-64 System V implementation with no
external symbols, mutable globals or heap allocation. It uses x87 extended
precision, SSE2 and, in MMseqs mode, FMA3. Use the default floating point
environment (round to nearest, gradual underflow, x87 extended precision).
Each worker needs its own output buffer.

## Calling convention

```c
struct stats { int64_t bits; double evalue; };
struct stats asm_hit_stats(int mode, int score,
                           int64_t query_length, int64_t target_length,
                           int64_t database_size, char text[64]);
int asm_evalue_text(int mode, char text[64], double evalue);
```

Pass mode in EDI, nonnegative raw score in ESI, positive lengths in RDX
and RCX, positive database size in R8 and text pointer in R9. Return signed
integer bits in RAX, E-value in XMM0, and a NUL-terminated string at the
supplied address. Invalid arguments return INT64_MIN and NaN, and clear
the string if the pointer is non-null.

- **0, gapped MMseqs.** Pass the total database residue count. The ALP
  area uses database residues and query length. The target length is checked
  but does not enter the calculation. Parameters match BLOSUM62 with 11/1
  gap costs in [evalue.rs](../../tools/mmseqs-fast/src/align/evalue.rs).
  E-value text uses a signed exponent of at least two digits, e.g.
  `1.973E-03`.
- **1, FastBio Foldseek alignment type 2.** Pass the number of target
  records. Supply the raw score on the dual 3Di/AA scale expected by
  [score_to_stats](../../tools/foldseek-fast/src/align.rs). The length
  correction depends on both lengths. The E-value uses the unrounded
  bit score. Text uses a compact exponent, e.g. `2.787E7`. This covers
  FastBio's fitted function only. It does not compute probability, TM-score,
  geometric superposition or an alternative Foldseek calibration.

The optional `asm_evalue_text` entry accepts mode in EDI, text pointer in
RSI and a finite binary64 with clear sign bit in XMM0. It returns the byte
count excluding NUL, or -22 on error. Base-10 integer arithmetic and a sticky
bit implement nearest-even rounding to four significant digits, including
subnormals and exponent carries.

## Validation

From this directory on an x86-64 Linux host with FMA3, GNU binutils,
glibc and Python 3.9 or later, run

```sh
python3 test_stats.py
STRICT_FP=1 python3 test_stats.py
```

The test assembles and links a temporary shared object, checks for undefined
symbols and exercises the System V ABI. It compares integer scores and
formatted bytes exactly against scalar formulas using host libm. It also
checks raw E-values with a numerical tolerance and reports all binary64
differences by count, with examples. The second command fails on **any**
raw difference. The x87 exponential and logarithm, power series and
continued fraction for the normal CDF can round differently from libm.
Even a difference hidden by text formatting can affect a cutoff decision.
These tests do not establish end-to-end search parity or throughput.
