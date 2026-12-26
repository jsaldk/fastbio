"""Run native prediction commands with and without shared embedding reuse."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def measure(label, command, folder, cache):
    out = folder / (label + ".tsv")
    env = os.environ.copy()
    env.pop("ENZO_PROTT5_CACHE_DIR", None)
    env.pop("ENZO_PROTT5_EXACT", None)
    if cache is not None:
        env.update(ENZO_PROTT5_EXACT="1", ENZO_PROTT5_CACHE_DIR=str(cache))
    args = [sys.executable, *command, "--out", str(out)]
    if Path(command[0]).name != "localisation_run.py":
        args.extend(["--work", str(folder / label)])
    start = time.perf_counter()
    proc = subprocess.run(args, env=env, stderr=subprocess.PIPE, text=True)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        proc.check_returncode()
    if cache is None:
        if "prott5: native catapro-fast (cuda)" not in proc.stderr:
            raise RuntimeError("no native GPU reference result")
        state = "off"
    else:
        state = "hit" if "prott5: exact hit n=" in proc.stderr else "miss"
        if f"prott5: exact {state} n=" not in proc.stderr:
            raise RuntimeError("missing exact cache event")
    with out.open(newline="") as src:
        reader = csv.reader(src, delimiter="\t")
        next(reader)
        count = sum(1 for _ in reader)
    if not count:
        raise RuntimeError("empty result")
    return out.read_bytes(), dict(run=label, seconds=elapsed, rows=count, cache=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--command", action="append", required=True,
                        help="JSON array starting with a runner path, omit --out and --work")
    args = parser.parse_args()
    passed = True
    with tempfile.TemporaryDirectory(dir=args.scratch) as root:
        folder = Path(root)
        for i, raw in enumerate(args.command):
            command = json.loads(raw)
            if (not isinstance(command, list) or not command or "--out" in command or "--work" in command
                    or Path(command[0]).name not in {"localisation_run.py", "tmbed_run.py", "unizyme_run.py"}):
                parser.error("invalid runner or managed flags")
            ref, measurement = measure(f"{i}-reference", command, folder, None)
            print(json.dumps(measurement), flush=True)
            for phase in ("first", "repeat"):
                result, measurement = measure(f"{i}-{phase}", command, folder, folder / "cache")
                measurement["byte_equal"] = result == ref
                passed &= (result == ref and (phase != "repeat" or measurement["cache"] == "hit")
                           and (i != 0 or phase != "first" or measurement["cache"] == "miss"))
                print(json.dumps(measurement), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
