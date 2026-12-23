#!/usr/bin/env python3
"""Compare diamond-fast tabular output against stock DIAMOND 2.1.24 oracle."""
import hashlib
import math
import sys
from collections import defaultdict


def load_tsv(path):
    by_q = defaultdict(list)
    pairs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            q, s = parts[0], parts[1]
            pident = float(parts[2])
            alen = int(parts[3])
            ev = float(parts[10])
            bs = float(parts[11])
            by_q[q].append((s, ev, bs, pident, alen))
            if (q, s) not in pairs or bs > pairs[(q, s)][1]:
                pairs[(q, s)] = (ev, bs, pident, alen)
    return by_q, pairs


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) < 3:
        print("usage: verify_parity.py <stock.tsv> <fast.tsv> [label]", file=sys.stderr)
        sys.exit(2)
    stock_path, fast_path = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else "compare"

    sq, sp = load_tsv(stock_path)
    fq, fp = load_tsv(fast_path)

    # Recall at E <= 1e-5 and E <= 1e-3
    for thr in (1e-5, 1e-3):
        ref_pairs = {k for k, v in sp.items() if v[0] <= thr}
        hit_any = sum(1 for k in ref_pairs if k in fp)
        hit_strict = sum(1 for k in ref_pairs if k in fp and fp[k][0] <= thr * 10.0)
        rec = 100.0 * hit_any / max(len(ref_pairs), 1)
        rec_s = 100.0 * hit_strict / max(len(ref_pairs), 1)
        print(f"[{label}] E<={thr:.0e} pair_recall={rec:.2f}% ({hit_any}/{len(ref_pairs)}) strict={rec_s:.2f}%")

    # Top-hit agreement on queries where stock has top hit E <= 1e-5
    top_total = 0
    top_exact = 0
    top_in_top3 = 0
    top_eq_or_better = 0
    top_bs_close = 0
    q_recalled = 0
    for q, hits in sq.items():
        if not hits or hits[0][1] > 1e-5:
            continue
        top_total += 1
        s_top = hits[0][0]
        s_bs = hits[0][2]
        fh = fq.get(q, [])
        if fh:
            q_recalled += 1
            if fh[0][0] == s_top:
                top_exact += 1
            if fh[0][0] == s_top or fh[0][2] >= s_bs - 1.0:
                top_eq_or_better += 1
            if any(x[0] == s_top for x in fh[:3]):
                top_in_top3 += 1
            if abs(fh[0][2] - s_bs) <= max(2.0, 0.03 * s_bs):
                top_bs_close += 1

    # Bitscore Pearson correlation on shared pairs
    xs, ys = [], []
    rel_errs = []
    for k, sv in sp.items():
        if k in fp:
            xs.append(sv[1])
            ys.append(fp[k][1])
            rel_errs.append(abs(sv[1] - fp[k][1]) / max(sv[1], 1.0))
    r = 0.0
    if len(xs) > 1:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        r = num / den if den > 0 else 0.0
    rel_errs.sort()
    med_err = 100.0 * rel_errs[len(rel_errs) // 2] if rel_errs else 0.0

    print(
        f"[{label}] query_recall={100.0 * q_recalled / max(top_total, 1):.2f}% ({q_recalled}/{top_total}) "
        f"top1_exact={100.0 * top_exact / max(top_total, 1):.2f}% ({top_exact}/{top_total}) "
        f"top1_eq_or_better={100.0 * top_eq_or_better / max(top_total, 1):.2f}% "
        f"in_top3={100.0 * top_in_top3 / max(top_total, 1):.2f}% "
        f"shared_pairs={len(xs)} bitscore_r={r:.5f} med_bs_err={med_err:.2f}% "
        f"fast_md5={md5_file(fast_path)}"
    )


if __name__ == "__main__":
    main()
