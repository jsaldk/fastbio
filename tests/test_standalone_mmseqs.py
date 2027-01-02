"""Opt-in native CLI regression suite. Pass an unpacked release and one standalone file."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def cases():
    result = [
        {"name": "help", "args": ["--help"]},
        {"name": "version", "args": ["version"]},
        {"name": "no arguments", "args": [], "exit": 1},
        {"name": "unknown module", "args": ["--invalid-module"], "exit": 1},
        {"name": "missing input", "args": ["createdb", "missing", "out"], "exit": 1},
    ]
    for name, data, status in [
        ("empty", "", 1), ("malformed", "??\n", 1),
        ("one character", ">a\nX\n", 0), ("long line", ">a\n" + "X" * 100000 + "\n", 0),
        ("CRLF", ">a\r\nX\r\n", 0), ("no final newline", ">a\nXX", 0),
        ("duplicate IDs", ">a\nX\n>a\nXX\n", 0),
    ]:
        result.append({"name": name, "args": ["createdb", "file with spaces", "out", "--threads", "1"],
                       "files": {"file with spaces": data}, "exit": status})
    result.append({"name": "truncated gzip", "args": ["createdb", "in.gz", "out", "--threads", "1"],
                   "files_hex": {"in.gz": "1f8b0800"}, "exit": 1})
    return result


def stress_cases():
    # Keep memory and thread bounds small enough for a shared CI host.
    for size in (1, 100000, 1000000):
        for threads in ("0", "1", "4", "bad"):
            yield {"name": f"length={size} threads={threads}",
                   "args": ["createdb", "in", "out", "--threads", threads],
                   "files": {"in": ">x\n" + "X" * size + "\n"},
                   "exit": int(threads == "bad")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("standalone")
    parser.add_argument("--stress", action="store_true", help="12 additional length and thread checks")
    args, extra = parser.parse_known_args()
    script = Path(__file__).resolve().parents[1] / "scripts/bench_standalone.py"
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / "cases.json"
        suite.write_text(json.dumps(list(stress_cases()) if args.stress else cases()))
        raise SystemExit(subprocess.call([sys.executable, script, args.release, args.standalone, suite, *extra]))
