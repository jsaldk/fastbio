"""Compare a standalone native Blood loop with each exact Rust append function."""
import json
import os
import random
import shutil
import struct
import tempfile
import time
from pathlib import Path

from run import HERE, TOOLS, command, compare, sha, source, summary


def cases(ty):
    bits = 32 if ty == "u32" else 64
    rng = random.Random(1123)
    limit = (1 << bits) - 1
    edge = [0, limit] + [10**i + d for i in range(len(str(limit))) for d in (-1, 0, 1)]
    for label, draw in [("small", lambda: rng.randrange(100)),
                        ("mixed", lambda: rng.getrandbits(rng.randint(1, bits))),
                        ("wide", lambda: rng.getrandbits(bits))]:
        vals = edge + [draw() for _ in range(262144 - len(edge))]
        yield label, struct.pack(f"<{len(vals)}Q", *vals), b"".join(b"%d\n" % x for x in vals)


def benchmark(work, name, case):
    _, fn, call, ty = source(case)
    control = (HERE / "control.rs").read_text().replace("// CALL_HELPER", call + ";")
    (work / "main.rs").write_text(fn + "\n" + control)
    command(["rustc", "--edition=2021", "-O", "-C", "target-cpu=x86-64-v3",
             "main.rs", "-o", "rust"], work)
    for label, data, expected in cases(ty):
        rows = []
        wall = []
        for i in range(14):
            inner, elapsed = {}, {}
            for variant in (["rust", "blood"] if i % 2 else ["blood", "rust"]):
                start = time.perf_counter_ns()
                proc = command([work / variant], work, input=data)
                elapsed[variant] = time.perf_counter_ns() - start
                compare([expected], [proc.stdout])
                inner[variant] = int(proc.stderr)
            if i >= 2:
                rows.append(inner)
                wall.append(elapsed)
        print("BATCH", json.dumps(dict(name=name, case=label, input_sha256=sha(data),
                                       output_sha256=sha(expected), inner=summary(rows),
                                       wall=summary(wall))), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(HERE / "batch", work / "batch")
        command(["blood", "build", "--release", "-o", work / "blood"], work / "batch")
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for tool, target in TOOLS.items():
            benchmark(work, tool, target)
