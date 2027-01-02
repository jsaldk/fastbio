"""End-to-end, one-file ufasta sizes -i comparison, with optional Rust backport."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

from fixtures import fixture
from run import HERE, REPO, command, compare, sha, summary


def edge_cases():
    yield from (b"", b">", b">x\n", b">z\n\n", b"prefix\n>a\nQQ", b"no header",
                b">a\n>b\n>c\n", b">z\r\nA>BC\r\nD\r\n", b">x\n\xff\0\n")
    rng = random.Random(1837)
    for _ in range(119):
        lines = [b">row"] + [rng.choice([b">next", b"", b"A>B", b"X" * rng.randrange(200)])
                             for _ in range(rng.randrange(1, 200))]
        yield rng.choice([b"\n", b"\r\n"]).join(lines) + rng.choice([b"", b"\n"])


def build(work, packed):
    shutil.copytree(HERE / "sizes", work / "sizes")
    command(["blood", "test"], work / "sizes")
    command(["blood", "build", "--release", "-o", work / "blood"], work / "sizes")
    programs = {"blood": [work / "blood"]}
    for name, root in (("rust", REPO), ("packed", packed)):
        if not root:
            continue
        dest = work / name
        shutil.copytree(root / "tools/ufasta-fast", dest, ignore=shutil.ignore_patterns("target"))
        flags = ["--features", "blood-backport"] if name == "packed" else []
        command(["cargo", "build", "--locked", "--release", *flags], dest,
                env=dict(os.environ, CARGO_TARGET_DIR=str(dest / "target")))
        programs[name] = [dest / "target/release/ufasta-fast", "sizes", "-i"]
    return programs


def benchmark(work, programs):
    data = work / "sizes.fa"

    def invoke(variant):
        start = time.perf_counter_ns()
        proc = command([*programs[variant], data], work)
        return time.perf_counter_ns() - start, [proc.stdout, proc.stderr]

    for count, raw in enumerate(edge_cases(), 1):
        data.write_bytes(raw)
        expected = invoke("rust")[1]
        for variant in programs.keys() - {"rust"}:
            compare(expected, invoke(variant)[1])
    print("SIZES edges", count, flush=True)
    for case in ["short", "medium", "wrapped", "long"]:
        if case == "short":
            fixture("ufasta", work, 17)
        else:
            width, lines, records = {"medium": (250, 1, 80000), "wrapped": (60, 4, 80000),
                                     "long": (2000, 1, 12000)}[case]
            with data.open("wb") as stream:
                for i in range(records):
                    stream.write(b">id%d\n" % i + (b"X" * (width + i % 23) + b"\n") * lines)
        expected = invoke("rust")[1]
        for variant in programs.keys() - {"rust"}:
            compare(expected, invoke(variant)[1])
        rows = []
        for order in list(itertools.permutations(programs)) * (2 if "packed" in programs else 6):
            row = {}
            for variant in order:
                row[variant], actual = invoke(variant)
                compare(expected, actual)
            rows.append(row)
        result = summary(rows)
        if "packed" in programs:
            result["vs_packed"] = summary([dict(rust=r["packed"], blood=r["blood"])
                                           for r in rows])["speedup"]
        print("SIZES", json.dumps(dict(case=case, input_sha256=sha(data.read_bytes()),
                                       output_sha256=sha(expected[0]), **result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, help="Checkout of the optional #56 Rust control")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        programs = build(work, args.packed)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        benchmark(work, programs)
