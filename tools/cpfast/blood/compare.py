"""Warm local regular-file trials. Use two different disposable filesystems."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

BIN = Path(__file__).resolve().parent
MIB = 1 << 20


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular file {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MIB), b""):
            h.update(chunk)
    return h.digest()


def run(args, left, right):
    if left.stat().st_dev == right.stat().st_dev:
        raise ValueError("use different filesystems to exercise copied moves")
    data = hashlib.shake_256(b"cpfast/blood").digest(args.mib * MIB)
    expected = hashlib.sha256(data).digest()
    rng = random.Random(62)
    for op in ("cp", "mv"):
        commands = {op: [op], "blood": [BIN / f"{op}-blood"]}
        commands["blood-4"] = [BIN / f"{op}-blood", "-j4"]
        for jobs in (1, 4):
            commands[f"fast-{jobs}"] = [BIN.parent / f"{op}fast", "-j", str(jobs)]
        samples = {name: [] for name in commands}
        src = left / "fixture"
        dst = right / "copy"
        for _ in range(args.repeat):
            order = list(commands)
            rng.shuffle(order)
            for name in order:
                src.write_bytes(data)
                if digest(src) != expected or os.path.lexists(dst):
                    raise ValueError("invalid trial state")
                start = time.perf_counter()
                subprocess.run([*commands[name], src, dst], check=True)
                samples[name].append(time.perf_counter() - start)
                if digest(dst) != expected:
                    raise ValueError("destination mismatch")
                if op == "cp" and digest(src) != expected:
                    raise ValueError("source changed")
                if op == "mv" and os.path.lexists(src):
                    raise ValueError("source still present")
                dst.unlink()
        medians = {k: statistics.median(v) for k, v in samples.items()}
        print(json.dumps(dict(operation=op, mib=args.mib, samples_s=samples, median_s=medians,
                              blood_speedup_vs={b: {k: v / medians[b] for k, v in medians.items()}
                                                for b in ("blood", "blood-4")},
                              checked=True)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-parent", default="/tmp")
    p.add_argument("--dest-parent", default="/dev/shm")
    p.add_argument("--mib", default=64, type=int)
    p.add_argument("--repeat", default=5, type=int)
    options = p.parse_args()
    if min(options.repeat, options.mib) < 1:
        p.error("positive MiB and repetitions required")
    with tempfile.TemporaryDirectory(dir=options.source_parent) as a, \
            tempfile.TemporaryDirectory(dir=options.dest_parent) as b:
        run(options, Path(a).resolve(), Path(b).resolve())
