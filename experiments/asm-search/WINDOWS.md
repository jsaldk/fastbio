# Buffered FASTA experiments

Run `make window-check` in this directory on a Linux x86-64 AVX2/FMA host.
The unchanged default build produces the mapped #78 control. The optional
`make windows` target assembles both alphabets as standalone static programs
in `build/normal` and `build/tiny` with the same arguments and output format.
No application defaults change.

Each database uses an independent buffered read cursor. The reader decodes
runs of 32 uppercase letters with AVX2 and handles mixed case, wrapping, CRLF
and split headers across refills. A window ends only at a record boundary.
The last record can exceed the nominal limit. Its arena grows geometrically
with the longest record. A bad input can leave partial stdout, so discard
output after any nonzero exit.

The normal build uses 128 KiB refills, 4 MiB decoded windows, at most 32
queries per batch and 65,536 bytes of buffered output. It replays the
seekable target for each query batch. The tiny build forces 37-byte refills,
1 KiB windows and three-query batches. Memory also includes the descriptor
arrays, per-worker query scratch, the batch by window score bytes and O(K)
ranked hits per query. It does not grow with the full target file size for
fixed record lengths, thread count and K.

A stable counting pass keeps each window's best K. The merge orders packed
keys by (255 minus score, original target ordinal) so equal scores at a
boundary preserve input order. Self hits use global indices. The verification
suite includes byte comparisons against mapped assembly for long queries,
wrapped sequences, ties, self hits, multiple query batches, saturation and
output buffer rollover. Also run `make check` against the FastBio CPU code.
