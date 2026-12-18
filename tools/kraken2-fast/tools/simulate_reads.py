#!/usr/bin/env python3
"""Deterministic read simulator for kraken2-fast parity and benchmark cohorts.

Draws reads from public genome FASTA files (in-DB and held-out organisms),
adds substitution errors, random strands, N runs, IUPAC codes, lower case,
short reads and pure random sequence, so every scanner/classifier branch is
exercised.

Usage:
  simulate_reads.py --genomes DIR [DIR...] --out PREFIX --n N
                    [--len 150] [--paired] [--fasta] [--seed 1] [--wrap 0]
                    [--len-min L --len-max L] [--mix edge|clean]
"""
import argparse
import os
import sys

import numpy as np

COMP = bytes.maketrans(b"ACGTacgtNn", b"TGCAtgcaNn")
IUPAC = np.frombuffer(b"RYKMSWBDHVN", dtype=np.uint8)
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def load_genomes(dirs):
    seqs, names = [], []
    for d in dirs:
        for fn in sorted(os.listdir(d)):
            if not fn.endswith((".fna", ".fa", ".fasta")):
                continue
            chunks = []
            with open(os.path.join(d, fn), "rb") as fh:
                for line in fh:
                    if not line.startswith(b">"):
                        chunks.append(line.strip().upper())
            seqs.append(np.frombuffer(b"".join(chunks), dtype=np.uint8))
            names.append(fn.rsplit(".", 1)[0])
    return seqs, names


def mutate(rng, read, mix):
    n = len(read)
    if n == 0:
        return read
    err = rng.random(n) < 0.01
    read[err] = BASES[rng.integers(0, 4, err.sum())]
    if mix != "edge":
        return read
    r = rng.random()
    if r < 0.05:  # N run
        s = rng.integers(0, n)
        read[s:s + rng.integers(1, 12)] = ord("N")
    elif r < 0.08:  # scattered IUPAC codes
        pos = rng.integers(0, n, rng.integers(1, 4))
        read[pos] = IUPAC[rng.integers(0, len(IUPAC), len(pos))]
    elif r < 0.10:  # lower-case stretch
        s = rng.integers(0, n)
        e = min(n, s + rng.integers(5, 60))
        read[s:e] = read[s:e] + 32
    elif r < 0.105:  # dot / dash gaps
        read[rng.integers(0, n)] = ord(".") if rng.random() < 0.5 else ord("-")
    return read


def draw(rng, seqs, length, mix):
    if mix == "edge" and rng.random() < 0.03:  # random (unclassifiable) sequence
        return BASES[rng.integers(0, 4, length)].copy()
    g = seqs[rng.integers(0, len(seqs))]
    if len(g) <= length:
        return g.copy()
    s = rng.integers(0, len(g) - length)
    read = g[s:s + length].copy()
    if rng.random() < 0.5:
        read = np.frombuffer(read.tobytes().translate(COMP)[::-1], dtype=np.uint8).copy()
    return read


def qual_string(rng, n, mix):
    q = np.clip(rng.normal(34, 6, n), 2, 41).astype(np.uint8)
    if mix == "edge" and rng.random() < 0.2:
        q[-rng.integers(1, max(2, n // 3)):] = rng.integers(2, 15)
    return (q + 33).tobytes()


def wrap(seq, width):
    if width <= 0:
        return seq + b"\n"
    return b"".join(seq[i:i + width] + b"\n" for i in range(0, len(seq), width)) or b"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--len", type=int, default=150)
    ap.add_argument("--len-min", type=int, default=0)
    ap.add_argument("--len-max", type=int, default=0)
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--fasta", action="store_true")
    ap.add_argument("--wrap", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mix", choices=["edge", "clean"], default="edge")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    seqs, _ = load_genomes(a.genomes)
    ext = "fa" if a.fasta else "fq"
    outs = [open(f"{a.out}_1.{ext}" if a.paired else f"{a.out}.{ext}", "wb")]
    if a.paired:
        outs.append(open(f"{a.out}_2.{ext}", "wb"))

    for i in range(a.n):
        if a.len_max:
            length = int(rng.integers(a.len_min, a.len_max + 1))
        elif a.mix == "edge" and rng.random() < 0.02:
            length = int(rng.integers(0, 40))  # shorter than k / l
        else:
            length = a.len
        frag = draw(rng, seqs, length * 2 + 200 if a.paired else length, a.mix)
        mates = [frag[:length]]
        if a.paired:
            tail = frag[-length:] if len(frag) >= length else frag
            mates.append(np.frombuffer(tail.tobytes().translate(COMP)[::-1], dtype=np.uint8).copy())
        for m, (fh, read) in enumerate(zip(outs, mates)):
            read = mutate(rng, read.copy(), a.mix)
            seq = read.tobytes()
            rid = f"read{i}"
            if a.paired:
                rid += f"/{m + 1}"
            desc = f" sim={a.seed}:{i}" if i % 3 else ""
            if a.fasta:
                fh.write(f">{rid}{desc}\n".encode() + wrap(seq, a.wrap))
            else:
                fh.write(f"@{rid}{desc}\n".encode() + seq + b"\n+\n" + qual_string(rng, len(seq), a.mix) + b"\n")
    for fh in outs:
        fh.close()


if __name__ == "__main__":
    sys.exit(main())
