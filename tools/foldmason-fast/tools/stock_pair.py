"""Strict, currently failing stock regression for the first two-leaf globin merge."""
import argparse
from pathlib import Path
import shutil
import tempfile

from stock_regression import run


def check(stock, candidate, source):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        paths = []
        for name in ("d1naza_", "d1urva_"):
            path = root / (name + ".pdb")
            shutil.copyfile(source / "regression" / "data" / name, path)
            paths.append(path)
        db = root / "shared"
        run(stock, "createdb", *paths, db)
        for binary, prefix in ((stock, "stock"), (candidate, "candidate")):
            run(binary, "structuremsa", db, root / prefix)
        for suffix in (".nw", "_aa.fa", "_3di.fa"):
            expected, actual = [
                (root / (prefix + suffix)).read_bytes()
                for prefix in ("stock", "candidate")
            ]
            if actual == expected:
                continue
            if suffix != ".nw":
                a, b = expected.splitlines(), actual.splitlines()
                if len(a) >= 2 and len(b) >= 2 and a[0] == b[0] and a[1] != b[1]:
                    x, y = a[1], b[1]
                    i = next((j for j, pair in enumerate(zip(x, y)) if pair[0] != pair[1]),
                             min(len(x), len(y)))
                    span = slice(max(0, i - 3), i + 7)
                    print(f"{a[0].decode()} column {i + 1}, stock {x[span]!r}, candidate {y[span]!r}")
            raise SystemExit(f"Stock mismatch in {suffix}")
        print("Exact globin pair tree, AA and 3Di")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock")
    parser.add_argument("candidate")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    check(args.stock, args.candidate, args.source)
