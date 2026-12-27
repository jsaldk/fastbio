"""Exact command replay for two read-only utility modes on frozen fixtures."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time


def manifest(tree):
    out = ["size\tmtime_ns\tsha256\trelpath\n"]
    for path in sorted(tree.rglob("*"), key=lambda p: str(p).encode()):
        if path.is_symlink() or not path.is_file():
            continue
        st = path.stat()
        name = str(path.relative_to(tree)).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        out.append(f"{st.st_size}\t{st.st_mtime_ns}\t{hashlib.sha256(path.read_bytes()).hexdigest()}\t{name}\n")
    return 0, "".join(out).encode()


def audit(path):
    data = path.read_bytes()
    matches = [x for x in re.findall(rb"[\t -~]{4,}", data) if b"abc" in x.lower()]
    lines = ["SHA256         ELF64  EXTRA  LEAKS  PATH", "-"*78,
             f"{hashlib.sha256(data).hexdigest()[:12]}   no     0      {len(matches):<6} {path}"]
    for s in matches[:5]:
        lines.append("  leak: " + s[:120].decode() + ("..." if len(s)>120 else ""))
    lines.append(f"\nsummary: files=1 symlinks_skipped=0 extra_ldd=0 leaks={len(matches)} status={'FAIL' if matches else 'PASS'}")
    return int(bool(matches)), ("\n".join(lines)+"\n").encode()


def check(mode, path, bench=False):
    exe = {"blood": "./" + mode}
    if "--full" in sys.argv:
        exe.update(stock="./stock-" + mode, backport="./port-files")
    if mode == "manifest":
        args, (rc, out) = ["hash", "--threads", "1", path], manifest(path)
    else:
        args, (rc, out) = ["--pattern", "AbC", path], audit(path)

    def invoke(arm):
        start = time.perf_counter_ns()
        p = subprocess.run([exe[arm], *args], capture_output=True, timeout=30)
        ns = time.perf_counter_ns() - start
        if (p.returncode, p.stdout, p.stderr) != (rc, out, b""):
            raise RuntimeError((mode, arm, rc, p.returncode, p.stdout[:300], out[:300], p.stderr[:300]))
        return ns

    for arm in exe:
        invoke(arm)
    if bench and "stock" in exe:
        orders = list(itertools.permutations(exe))*2
        random.Random(2026).shuffle(orders)
        rows = [{arm: invoke(arm) for arm in order} for order in orders]
        print(json.dumps(dict(mode=mode, speedup={k:round(statistics.median(
            r["stock"]/r[k] for r in rows), 3) for k in exe}, ns=rows)))


def run(root):
    tree = root/"tree"
    tree.mkdir()
    check("manifest", tree)
    (tree/"a").mkdir()
    (tree/"a"/"cycle").symlink_to(tree)
    (tree/"broken").symlink_to("missing")
    for i, name in enumerate(["a/a", "a+", "a-", "hello world", "a/z", "x\ny", "y\tz", "a\\b", "ø", "x\ry"]):
        p = tree/name
        p.write_bytes(random.Random(i).randbytes(100*i))
        os.utime(p, ns=(123456789123456789, 123456789123456789 + i))
        check("manifest", tree)
    p = root/"asset"
    for data in [b"", b"abc", b"AbCx", b"zAbc\t", b"\x80aBc\xff", b"z"*120+b"aBc",
                 b"ABCz\x00"*10] + [random.Random(i).randbytes(2048*i) for i in range(24)]:
        p.write_bytes(data)
        check("audit", p)
    p.write_bytes(b"fixture-record\n"*500000)
    check("audit", p, True)
    for i in range(512):
        (tree/str(i)).write_bytes(random.Random(i).randbytes(8192))
    check("manifest", tree, True)
    print("12 manifests and 32 asset checks passed per binary")


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as d:
        run(Path(d))
