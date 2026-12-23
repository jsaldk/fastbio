#!/usr/bin/env python3
"""Compare two MMseqs2-style tabular result files (format-mode 0).

Usage: compare_m8.py <upstream.m8> <ours.m8>
Reports exact line identity (multiset), hit (query,target) recall/precision vs upstream,
and agreement of evalue/bits on shared hits. Prints one JSON object.
"""
import json, sys
from collections import Counter

def load(p):
    lines = open(p).read().splitlines()
    pairs = {}
    for ln in lines:
        f = ln.split('\t')
        pairs.setdefault((f[0], f[1]), f)
    return lines, pairs

up_lines, up = load(sys.argv[1])
our_lines, ours = load(sys.argv[2])
cu, co = Counter(up_lines), Counter(our_lines)
same_lines = sum((cu & co).values())
shared = set(up) & set(ours)
same_order = up_lines == our_lines
def col_eq(i):
    return sum(1 for k in shared if len(up[k]) > i and len(ours[k]) > i and up[k][i] == ours[k][i])
res = {
    "upstream_lines": len(up_lines), "our_lines": len(our_lines),
    "identical_lines": same_lines,
    "identical_lines_pct": round(100.0 * same_lines / max(1, len(up_lines)), 4),
    "byte_identical_file": same_order,
    "upstream_hits": len(up), "our_hits": len(ours), "shared_hits": len(shared),
    "hit_recall_pct": round(100.0 * len(shared) / max(1, len(up)), 4),
    "hit_precision_pct": round(100.0 * len(shared) / max(1, len(ours)), 4),
    "shared_identical_rows_pct": round(100.0 * sum(1 for k in shared if up[k] == ours[k]) / max(1, len(shared)), 4),
}
print(json.dumps(res))
