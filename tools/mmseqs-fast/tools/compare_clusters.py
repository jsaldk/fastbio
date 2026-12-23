#!/usr/bin/env python3
"""Compare two MMseqs2 `_cluster.tsv` files (representative<TAB>member).

Usage: compare_clusters.py <upstream_cluster.tsv> <ours_cluster.tsv>
Reports: identical files, % members with the same representative, #clusters each,
and pair-counting agreement (adjusted Rand index) of the two partitions. Prints JSON.
"""
import json, sys
from collections import Counter

def load(p):
    rep = {}
    for ln in open(p):
        r, m = ln.rstrip('\n').split('\t')
        rep[m] = r
    return rep

a, b = load(sys.argv[1]), load(sys.argv[2])
members = set(a) | set(b)
same = sum(1 for m in members if a.get(m) == b.get(m))
def comb2(n):
    return n * (n - 1) // 2
ca, cb = Counter(a.values()), Counter(b.values())
cab = Counter((a.get(m), b.get(m)) for m in members)
sum_ab = sum(comb2(v) for v in cab.values())
sum_a = sum(comb2(v) for v in ca.values())
sum_b = sum(comb2(v) for v in cb.values())
n = comb2(len(members))
exp = sum_a * sum_b / n if n else 0
mx = (sum_a + sum_b) / 2
ari = (sum_ab - exp) / (mx - exp) if mx != exp else 1.0
print(json.dumps({
    "members": len(members), "upstream_clusters": len(ca), "our_clusters": len(cb),
    "same_representative_pct": round(100.0 * same / max(1, len(members)), 4),
    "adjusted_rand_index": round(ari, 6),
    "byte_identical_file": open(sys.argv[1]).read() == open(sys.argv[2]).read(),
}))
