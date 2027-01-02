"""Scalar two-phase MAFFT mixed-tree oracle for tree.s."""
import random
import struct
import subprocess
import sys


def reference(n, values):
    rows = [[0.0] * n for _ in range(n)]
    values = iter(values)
    for i in range(n):
        for j in range(i + 1, n):
            rows[i][j] = rows[j][i] = next(values)
    live = list(range(n))
    distance = [float("inf")] * n
    nearest = [0] * n
    heights = [0.0] * n

    def refresh(i):
        split = live.index(i)
        order = live[split + 1:] + live[:split]
        nearest[i] = min(order, key=rows[i].__getitem__)
        distance[i] = rows[i][nearest[i]]

    for i in live:
        refresh(i)
    out = bytearray()
    while len(live) > 1:
        chosen = min(live[:-1], key=distance.__getitem__)
        a, b = sorted((chosen, nearest[chosen]))
        height = distance[chosen] * 0.5
        out.extend(struct.pack("<QQdd", a, b, height-heights[a], height-heights[b]))
        distance[a] = 999.9
        for i in live:
            if i in (a, b):
                continue
            x, y = rows[i][a], rows[i][b]
            d = min(x, y) * 0.9 + (x + y) * 0.05
            rows[i][a] = rows[a][i] = d
            if d < distance[i]:
                distance[i], nearest[i] = d, a
            if d < distance[a]:
                distance[a], nearest[a] = d, i
            if nearest[i] == b:
                nearest[i] = a
        live.remove(b)
        for i in live:
            if nearest[i] == a and rows[i][a] > distance[i]:
                refresh(i)
        heights[a] = height
    return bytes(out)


def check(program):
    rng = random.Random(33111)
    cases = records = 0
    for n in [2, 3, 4, 5, 9, 16, 17, 18, 31, 32, 63, 128]:
        size = n*(n-1)//2
        for mode in range(20):
            if mode == 0:
                vals = [1.0] * size
            elif mode < 7:
                vals = [rng.choice([0.0, -0.0, 5e-324, 1.0, 10.0]) for _ in range(size)]
            elif mode < 14:
                vals = [rng.randrange(8)*0.125 for _ in range(size)]
            else:
                vals = [rng.random()*10 for _ in range(size)]
            data = struct.pack("<Q", n) + struct.pack(f"<{size}d", *vals)
            got = subprocess.check_output([program], input=data, timeout=5)
            if got != reference(n, vals):
                raise RuntimeError(f"mismatch {n=} {mode=}")
            cases += 1
            records += n-1
    bad = [b"", data[:-1], data+b"x", struct.pack("<Q", 1), struct.pack("<Q", 100001)]
    for x in (float("nan"), -1.0, 10.25, float("inf"), -float("inf")):
        bad.append(struct.pack("<Qd", 2, x))
    for payload in bad:
        result = subprocess.run([program], input=payload, stdout=subprocess.PIPE, timeout=5)
        if result.returncode != 2 or result.stdout:
            raise RuntimeError("expected rejection without partial output")
    print(f"{program}: {cases} trees, {records} merges byte-exact, {len(bad)} invalid inputs rejected")


if __name__ == "__main__":
    for executable in sys.argv[1:] or ["./tree"]:
        check(executable)
