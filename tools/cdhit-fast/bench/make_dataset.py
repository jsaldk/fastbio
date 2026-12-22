#!/usr/bin/env python3
"""Reservoir-sample N FASTA records from the first M records of a stream.

usage: zcat big.fasta.gz | make_dataset.py N M SEED > out.fasta
Sequences are re-wrapped at 60 columns; headers are kept verbatim.
"""
import random
import sys


def records(fh):
    head, seq = None, []
    for line in fh:
        line = line.rstrip("\n")
        if line.startswith(">"):
            if head is not None:
                yield head, "".join(seq)
            head, seq = line, []
        elif head is not None:
            seq.append(line.strip())
    if head is not None:
        yield head, "".join(seq)


def main():
    n, m, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rng = random.Random(seed)
    pool = []
    for i, rec in enumerate(records(sys.stdin)):
        if i >= m:
            break
        if len(pool) < n:
            pool.append((i, rec))
        else:
            j = rng.randrange(i + 1)
            if j < n:
                pool[j] = (i, rec)
    pool.sort()
    out = sys.stdout
    for _, (head, seq) in pool:
        out.write(head + "\n")
        for k in range(0, len(seq), 60):
            out.write(seq[k:k + 60] + "\n")


if __name__ == "__main__":
    main()
