"""Reproduce the offline reference file from original tools, on stdout."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def capture(directory, path):
    def run(*argv):
        data = subprocess.check_output([directory / argv[0], *argv[1:], path])
        if not data:
            raise ValueError(f"Empty output for {argv} on {path}")
        return data.decode("ascii")

    # Project ID and length from seqtk's tabular output. No FastBio input.
    rows = run("seqtk", "comp").splitlines()
    lengths = "".join("\t".join(row.split("\t")[:2]) + "\n" for row in rows)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "clean": run("seqtk", "seq", "-C", "-l", "0"),
        "upper": run("seqtk", "seq", "-U", "-l", "60"),
        "lengths": lengths,
        "index": run("ufasta", "sizes", "-H", "-i"),
        "one": run("ufasta", "one"),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 capture.py STOCK_BIN_DIR")
    fasta = Path(__file__).resolve().parent / "fasta"
    results = {p.name: capture(Path(sys.argv[1]).resolve(), p) for p in sorted(fasta.glob("*.fa"))}
    print(json.dumps(results, indent=2))
