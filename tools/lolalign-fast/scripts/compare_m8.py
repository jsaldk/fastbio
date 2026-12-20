#!/usr/bin/env python3
"""Compare two Foldseek-style m8 files in the default 12-column format.

usage: compare_m8.py REFERENCE.m8 CANDIDATE.m8 [--top K]

Rows are joined on (query, target). Reports identical rows, the largest
difference of the score column (evalue = normalised LoLscore) and the probability
column (bits), and how many per-query hit rankings agree (all hits and top K).
Exit status is 0 when every reference pair is present in the candidate.
"""
import sys


def load(path):
    rows = {}
    order = {}
    for line in open(path):
        a = line.rstrip("\n").split("\t")
        if len(a) < 12:
            continue
        rows[(a[0], a[1])] = a
        order.setdefault(a[0], []).append(a[1])
    return rows, order


def ranking(rows, query, targets):
    # rank by score (column 11) descending, ties by target name for a stable order
    return sorted(targets, key=lambda t: (-float(rows[(query, t)][10]), t))


def main():
    args = sys.argv[1:]
    top = 10
    if "--top" in args:
        i = args.index("--top")
        top = int(args[i + 1])
        del args[i : i + 2]
    ref, ref_order = load(args[0])
    cand, _ = load(args[1])
    missing = [k for k in ref if k not in cand]
    extra = [k for k in cand if k not in ref]
    same = sum(1 for k in ref if k in cand and cand[k] == ref[k])
    dscore = dprob = 0.0
    for k, a in ref.items():
        b = cand.get(k)
        if b is None:
            continue
        dscore = max(dscore, abs(float(a[10]) - float(b[10])))
        dprob = max(dprob, abs(float(a[11]) - float(b[11])))
    rank_all = rank_top = 0
    for q, ts in ref_order.items():
        if any((q, t) not in cand for t in ts):
            continue
        r = ranking(ref, q, ts)
        c = ranking(cand, q, ts)
        rank_all += r == c
        rank_top += r[:top] == c[:top]
    nq = len(ref_order)
    print(
        f"pairs_ref={len(ref)} pairs_cand={len(cand)} missing={len(missing)} extra={len(extra)} "
        f"identical_rows={same} max|d_score|={dscore:.3g} max|d_prob|={dprob:.3g} "
        f"queries={nq} ranking_identical={rank_all} top{top}_identical={rank_top}"
    )
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
