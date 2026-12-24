#!/usr/bin/env python3
import argparse
import random
from pathlib import Path

BASES = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def gen_genome(length: int, seed: int, num_repeats: int = 2, repeat_len: int = 1800) -> str:
    rng = random.Random(seed)
    seq = [BASES[rng.randrange(4)] for _ in range(length)]
    for _ in range(num_repeats):
        if length < repeat_len * 4:
            break
        src = rng.randrange(0, length - repeat_len)
        dst = rng.randrange(0, length - repeat_len)
        if abs(src - dst) < repeat_len * 2:
            continue
        rep = seq[src:src + repeat_len]
        seq[dst:dst + repeat_len] = rep
    return "".join(seq)


def mutate_read(seq: str, rng: random.Random, sub_r: float, ins_r: float, del_r: float) -> str:
    out = []
    i = 0
    n = len(seq)
    while i < n:
        u = rng.random()
        if u < del_r:
            i += 1
            continue
        if u < del_r + ins_r:
            out.append(BASES[rng.randrange(4)])
            # do not advance i
            continue
        if u < del_r + ins_r + sub_r:
            b = seq[i]
            alt = BASES[(BASES.index(b) + 1 + rng.randrange(3)) % 4]
            out.append(alt)
            i += 1
            continue
        out.append(seq[i])
        i += 1
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--genome-size", type=int, default=500_000)
    ap.add_argument("--coverage", type=float, default=25.0)
    ap.add_argument("--min-len", type=int, default=5000)
    ap.add_argument("--max-len", type=int, default=10000)
    ap.add_argument("--sub-rate", type=float, default=0.03)
    ap.add_argument("--ins-rate", type=float, default=0.04)
    ap.add_argument("--del-rate", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    genome = gen_genome(args.genome_size, args.seed)
    truth_path = out_dir / f"{args.prefix}.truth.fasta"
    with open(truth_path, "w") as f:
        f.write(f">{args.prefix}_truth len={len(genome)}\n")
        for i in range(0, len(genome), 80):
            f.write(genome[i:i + 80] + "\n")

    reads_path = out_dir / f"{args.prefix}.reads.fasta"
    target_bp = int(args.genome_size * args.coverage)
    emitted = 0
    rid = 0
    with open(reads_path, "w") as f:
        while emitted < target_bp:
            rlen = rng.randint(args.min_len, args.max_len)
            start = rng.randrange(0, len(genome))
            if start + rlen <= len(genome):
                sub = genome[start:start + rlen]
            else:
                # circular wrap
                sub = genome[start:] + genome[:(start + rlen) - len(genome)]
            if rng.random() < 0.5:
                sub = revcomp(sub)
            noisy = mutate_read(sub, rng, args.sub_rate, args.ins_rate, args.del_rate)
            f.write(f">read_{rid:06d}\n")
            for i in range(0, len(noisy), 80):
                f.write(noisy[i:i + 80] + "\n")
            emitted += len(noisy)
            rid += 1

    print(f"wrote {truth_path} ({len(genome)} bp) and {reads_path} ({rid} reads, {emitted} bp, {emitted/len(genome):.1f}x)")


if __name__ == "__main__":
    main()
