#!/usr/bin/env python3
"""Compare two Newick trees: byte-identical?, Robinson-Foulds distance (unrooted,
on leaf-name bipartitions), max |branch length| and support differences on shared splits.
usage: compare_trees.py a.nwk b.nwk"""
import sys, re

def parse(s):
    s = s.strip().rstrip(';')
    pos = 0
    def node():
        nonlocal pos
        children = []
        if s[pos] == '(':
            pos += 1
            while True:
                children.append(node())
                if s[pos] == ',':
                    pos += 1; continue
                if s[pos] == ')':
                    pos += 1; break
        m = re.compile(r"('[^']*'|[^,():;]*)(:[-+0-9.eE]+)?").match(s, pos)
        label, blen = m.group(1), m.group(2)
        pos = m.end()
        return {'c': children, 'label': label, 'len': float(blen[1:]) if blen else None}
    return node()

def splits(tree):
    leaves = []
    def collect(n):
        if not n['c']:
            leaves.append(n['label'].strip("'"))
        for c in n['c']: collect(c)
    collect(tree)
    allset = frozenset(leaves)
    anchor = min(leaves)
    out = {}
    def walk(n):
        if not n['c']:
            st = frozenset([n['label'].strip("'")])
        else:
            st = frozenset().union(*[walk(c) for c in n['c']])
        side = st if anchor not in st else allset - st
        if 1 < len(side) < len(allset) - 1:
            sup = None
            if n['c'] and n['label']:
                try: sup = float(n['label'])
                except ValueError: pass
            out[side] = (n['len'], sup)
        elif len(side) == 1:
            out[side] = (n['len'], None)
        return st
    walk(tree)
    return allset, out

a, b = open(sys.argv[1]).read(), open(sys.argv[2]).read()
if a == b:
    print("IDENTICAL"); sys.exit(0)
la, sa = splits(parse(a)); lb, sb = splits(parse(b))
assert la == lb, "leaf sets differ"
ia = {k for k in sa if len(k) > 1}; ib = {k for k in sb if len(k) > 1}
rf = len(ia ^ ib)
shared = [k for k in sa if k in sb]
dl = max((abs(sa[k][0] - sb[k][0]) for k in shared if sa[k][0] is not None and sb[k][0] is not None), default=0)
ds = max((abs(sa[k][1] - sb[k][1]) for k in shared if sa[k][1] is not None and sb[k][1] is not None), default=0)
print(f"DIFFERENT rf={rf} (of {len(ia)+len(ib)} internal splits, normalized {rf/max(1,len(ia)+len(ib)):.4f}) max_dlen={dl:.3g} max_dsupport={ds:.3g}")
