"""Time whole CPU processes, including input and startup. Require exact stdout."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def generate(labels):
    nodes = [f"leaf{i}:0.125" for i in labels]
    while len(nodes) > 1:
        row = [f"({a},{b})0.96:0.2" for a, b in zip(nodes[::2], nodes[1::2])]
        if len(nodes) % 2:
            row.append(nodes[-1])
        nodes = row
    return nodes[0] + ";\n"


def bench(binary, pair, repeats):
    ref = Path(__file__).with_name("compare_trees.py")
    cmds = [[sys.executable, ref, *pair], [binary, *pair]]
    expected = subprocess.check_output(cmds[0])
    if expected.strip() == b"IDENTICAL":
        raise ValueError("use distinct trees to benchmark split comparisons")
    times = [[], []]
    for i in range(repeats+1):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            output = subprocess.check_output(cmds[j])
            elapsed = (perf_counter_ns() - start) / 1e6
            if output != expected:
                raise RuntimeError(f"mismatch: {output!r} vs {expected!r}")
            if i:
                times[j].append(elapsed)
    old, new = map(median, times)
    print(json.dumps({"input_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in pair],
                      "result": expected.decode().strip(), "reference_ms": times[0],
                      "native_ms": times[1], "median_ms": [old, new], "speedup": old/new}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--near", action="store_true", help="swap two leaves instead of shuffling all")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair", type=Path, nargs=2)
    group.add_argument("--leaves", type=int, help="synthetic balanced trees with permuted labels")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.near and (args.leaves is None or args.leaves < 8):
        parser.error("--near needs --leaves >= 8")
    if args.pair:
        bench(args.binary.resolve(), args.pair, args.repeats)
        return
    if args.leaves < 4:
        parser.error("--leaves must be at least 4")
    with tempfile.TemporaryDirectory() as d:
        pair = [Path(d)/f"{i}.nwk" for i in range(2)]
        labels = list(range(args.leaves))
        pair[0].write_text(generate(labels))
        if args.near:
            k = args.leaves // 2
            labels[k], labels[3] = labels[3], labels[k]
        else:
            random.Random(71339).shuffle(labels)
        pair[1].write_text(generate(labels))
        bench(args.binary.resolve(), pair, args.repeats)


if __name__ == "__main__":
    main()
