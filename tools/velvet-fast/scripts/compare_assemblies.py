#!/usr/bin/env python3
import sys

def read_fasta(path):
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

def stats(seqs):
    lens = sorted((len(s) for s in seqs), reverse=True)
    total = sum(lens)
    mx = lens[0] if lens else 0
    half = (total + 1) // 2
    acc = 0
    n50 = 0
    for l in lens:
        acc += l
        if acc >= half:
            n50 = l
            break
    return len(seqs), total, n50, mx

_COMP = str.maketrans("ACGT", "TGCA")
def canon_kmers(seqs, k=31):
    s = set()
    for seq in seqs:
        if len(seq) < k:
            continue
        for i in range(len(seq) - k + 1):
            km = seq[i:i+k]
            if "N" in km:
                continue
            rc = km.translate(_COMP)[::-1]
            s.add(km if km <= rc else rc)
    return s

def main():
    ref_fa, qry_fa = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 31
    ref_s = read_fasta(ref_fa)
    qry_s = read_fasta(qry_fa)
    rc, rt, rn50, rmx = stats(ref_s)
    qc, qt, qn50, qmx = stats(qry_s)
    rk = canon_kmers(ref_s, k)
    qk = canon_kmers(qry_s, k)
    inter = len(rk & qk)
    union = len(rk | qk)
    jacc = inter / union if union else 1.0
    rec = inter / len(rk) if rk else 1.0
    prec = inter / len(qk) if qk else 1.0
    print(f"ref: contigs={rc} total={rt} n50={rn50} max={rmx} {k}mers={len(rk)}")
    print(f"qry: contigs={qc} total={qt} n50={qn50} max={qmx} {k}mers={len(qk)}")
    print(f"k={k} jaccard={jacc:.4f} recall={rec:.4f} precision={prec:.4f} inter={inter} union={union}")

if __name__ == "__main__":
    main()
