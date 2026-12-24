#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_fasta(path: Path):
    seqs = []
    cur = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur).upper())
                    cur = []
            else:
                cur.append(line)
        if cur:
            seqs.append("".join(cur).upper())
    return seqs


def canonical_kmers(seqs, k: int):
    km = set()
    for s in seqs:
        n = len(s)
        if n < k:
            continue
        rc = revcomp(s)
        for i in range(n - k + 1):
            a = s[i:i + k]
            if "N" in a:
                continue
            b = rc[n - k - i:n - i]
            km.add(a if a <= b else b)
    return km


def contiguity(seqs):
    lens = sorted((len(s) for s in seqs), reverse=True)
    total = sum(lens)
    largest = lens[0] if lens else 0
    half = (total + 1) // 2
    acc = 0
    n50 = 0
    for l in lens:
        acc += l
        if acc >= half:
            n50 = l
            break
    return len(lens), total, largest, n50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--contigs", required=True)
    ap.add_argument("--k", type=int, default=21)
    ap.add_argument("--label", default="asm")
    args = ap.parse_args()

    truth = load_fasta(Path(args.truth))
    ctgs = load_fasta(Path(args.contigs))
    n_ctg, total_bp, largest, n50 = contiguity(ctgs)
    kt = canonical_kmers(truth, args.k)
    kc = canonical_kmers(ctgs, args.k)
    inter = len(kt & kc)
    union = len(kt | kc)
    prec = inter / len(kc) if kc else 0.0
    rec = inter / len(kt) if kt else 0.0
    jacc = inter / union if union else 0.0
    truth_bp = sum(len(s) for s in truth)
    res = {
        "label": args.label,
        "contigs": n_ctg,
        "total_bp": total_bp,
        "truth_bp": truth_bp,
        "largest_bp": largest,
        "n50_bp": n50,
        "k": args.k,
        "kmer_precision": round(prec, 5),
        "kmer_recall": round(rec, 5),
        "kmer_jaccard": round(jacc, 5),
        "est_error_pct": round((1.0 - (prec ** (1.0 / args.k))) * 100.0, 3) if prec > 0 else 100.0,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
