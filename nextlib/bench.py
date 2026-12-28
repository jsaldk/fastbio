"""Warm file benchmark for the buffered reader, with full equality checks."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from nextlib import fasta


def simple(path, lengths):
    rows = []
    key, parts = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if key is not None:
                rows.append((key, "".join(parts)))
            key, parts = line[1:].strip(), []
        elif line.strip():
            parts.append(line.strip())
    if key is not None:
        rows.append((key, "".join(parts)))
    return [len(s) for _, s in rows] if lengths else rows


def shared(path, lengths):
    with path.open(encoding="utf-8") as source:
        op = fasta.lengths if lengths else fasta.records
        return list(op(source, splitlines=True))


def benchmark(path, rounds):
    for lengths in (False, True):
        reference = simple(path, lengths)
        times = {fn: [] for fn in (shared, simple)}
        for i in range(rounds):
            for fn in ((shared, simple) if i % 2 else (simple, shared)):
                start = perf_counter_ns()
                result = fn(path, lengths)
                times[fn].append((perf_counter_ns() - start) / 1e6)
                if result != reference:
                    raise ValueError(f"{fn.__name__} differs from reference")
                del result
        speedup = median(a/b for a, b in zip(times[simple], times[shared]))
        print(f"{path.name} {fasta.BACKEND} {'lengths' if lengths else 'records'} "
              f"{len(reference)} exact, {median(times[simple]):.2f} -> "
              f"{median(times[shared]):.2f} ms, paired {speedup:.2f}x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--rounds", default=10, type=int)
    args = p.parse_args()
    if args.rounds < 2:
        p.error("use at least two rounds")
    for path in args.files:
        benchmark(path, args.rounds)
