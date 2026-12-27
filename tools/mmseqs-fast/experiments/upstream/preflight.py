"""Validate the full reference replay and record inputs before any compilation."""
import json
from pathlib import Path
import sys
from build import digest, disjoint


def verify(target, train, standard, linear):
    disjoint(train, [standard, linear])
    result = {}
    for name, path, expected in (("target", target, 575748), ("train", train, None),
                                 ("standard", standard, 1000), ("linear", linear, 10000)):
        with path.open("rb") as f:
            count = sum(line.startswith(b">") for line in f)
        if expected and count != expected:
            raise ValueError(f"{name}: expected {expected} FASTA records, found {count}")
        result[name] = dict(records=count, sha256=digest(path))
    return result


if __name__ == "__main__":
    target, train, standard, linear, output = map(Path, sys.argv[1:])
    data = verify(target, train, standard, linear)
    with output.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
