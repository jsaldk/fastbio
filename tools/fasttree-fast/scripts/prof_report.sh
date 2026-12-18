#!/bin/bash
# usage: prof_report.sh <binary> <samples-file> [top]
# Symbolises FT_PROF samples (inlined frames collapsed to the outermost
# non-std function) and prints a flat profile.
# Samples are tagged M (main thread) / W (worker); THREAD=M or THREAD=W filters.
bin=$1; f=$2; top=${3:-40}
case "${THREAD:-}" in
  M|W) grep "^${THREAD}" $f | cut -c2- > $f.sel ;;
  *) sed 's/^[MW]//' $f > $f.sel ;;
esac
f=$f.sel
sort $f | uniq -c | sort -rn | awk '{print $2" "$1}' > $f.cnt
python3 - "$bin" "$f.cnt" "$top" <<'PY'
import sys, subprocess, collections
binp, cnt, top = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [l.split() for l in open(cnt)]
addrs = ["0x"+a for a,_ in rows]
out = subprocess.run(["addr2line","-f","-i","-C","-a","-e",binp], input="\n".join(addrs), capture_output=True, text=True).stdout.splitlines()
# parse blocks: address line then (func, file:line) pairs
res = {}; i = 0; cur=None
while i < len(out):
    l = out[i]
    if l.startswith("0x"):
        cur = l; res[cur] = []; i += 1; continue
    res[cur].append(l); i += 2
tot = collections.Counter(); inner = collections.Counter()
N = sum(int(c) for _,c in rows)
for (a,c) in rows:
    fr = res.get("0x"+a.rjust(16,"0"), None) or res.get("0x"+a, [])
    if not fr:
        key = "?"
        tot[key] += int(c); inner[key]+=int(c); continue
    # innermost frame = fr[0]; outermost = fr[-1]
    inner[fr[0].split("<")[0][:90]] += int(c)
    names = [x for x in fr if "core::" not in x and "alloc::" not in x and "std::" not in x]
    tot[(names[0] if names else fr[0])[:90]] += int(c)
print(f"total samples {N}")
print("== innermost non-std function (self) ==")
for k,v in tot.most_common(top): print(f"{100*v/N:6.2f}% {v:8d} {k}")
PY
