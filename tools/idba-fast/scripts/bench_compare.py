#!/usr/bin/env python3
"""Compare assembled FASTA files: N50, total length, contig count, and 31-mer Jaccard/recall/precision."""
import hashlib
import sys
from pathlib import Path

TRANS = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(s: str) -> str:
    return s.translate(TRANS)[::-1]


def read_fasta(path: Path):
    seqs = []
    cur = []
    with open(path, "r") as f:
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


def n50_stats(seqs):
    lens = sorted((len(s) for s in seqs), reverse=True)
    total = sum(lens)
    if total == 0:
        return 0, 0, 0, 0
    half = total / 2
    acc = 0
    n50 = 0
    for l in lens:
        acc += l
        if acc >= half:
            n50 = l
            break
    return len(lens), total, n50, lens[0]


def canonical_kmers(seqs, k=31):
    s = set()
    for seq in seqs:
        if len(seq) < k:
            continue
        for i in range(len(seq) - k + 1):
            sub = seq[i : i + k]
            if "N" in sub:
                continue
            rc = revcomp(sub)
            s.add(sub if sub <= rc else rc)
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) < 3:
        print("usage: bench_compare.py <stock_contig.fa> <fast_contig.fa> [k=31]")
        sys.exit(2)
    stock_p = Path(sys.argv[1])
    fast_p = Path(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 31

    stock_seqs = read_fasta(stock_p)
    fast_seqs = read_fasta(fast_p)

    sc, st, sn50, smax = n50_stats(stock_seqs)
    fc, ft, fn50, fmax = n50_stats(fast_seqs)

    sk = canonical_kmers(stock_seqs, k)
    fk = canonical_kmers(fast_seqs, k)
    inter = len(sk & fk)
    union = len(sk | fk)
    jac = (inter / union * 100.0) if union else 100.0
    rec = (inter / len(sk) * 100.0) if sk else 100.0
    prec = (inter / len(fk) * 100.0) if fk else 100.0

    print(f"STOCK  contigs={sc} total={st} N50={sn50} max={smax} sha={sha256_file(stock_p)[:16]}")
    print(f"FAST   contigs={fc} total={ft} N50={fn50} max={fmax} sha={sha256_file(fast_p)[:16]}")
    print(f"KMER{k} stock={len(sk)} fast={len(fk)} inter={inter} jaccard={jac:.2f}% recall={rec:.2f}% precision={prec:.2f}%")


if __name__ == "__main__":
    main()
