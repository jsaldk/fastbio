"""Derive the two missing inputs from the approved linear queries and a training pool."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from build import digest, query_keys
from preflight import verify


def records(path):
    # The original bytes, including wrapped sequence lines, are kept intact.
    current = []
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b">"):
                if current:
                    yield current
                current = [line]
            elif current:
                current.append(line)
            elif line.strip():
                raise ValueError(f"expected uncompressed FASTA in {path}")
    if current:
        yield current


def derive(target, linear, pool, out):
    if out.exists():
        raise FileExistsError(out)
    ids, sequences = query_keys(linear)
    query_keys(pool)  # Reject malformed records even if filtered out below.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        standard, train = tmp / "search.fa", tmp / "train.fa"
        with standard.open("xb") as f:
            for i, record in enumerate(records(linear)):
                if i == 1000:
                    break
                f.writelines(record)
        with train.open("xb") as f:
            for record in records(pool):
                name = record[0][1:].split()[0]
                seq = b"".join(b"".join(record[1:]).split()).upper()
                if name not in ids and hashlib.sha256(seq).digest() not in sequences:
                    f.writelines(record)
        if not train.stat().st_size:
            raise ValueError("no independent training queries remain")
        manifest = verify(target, train, standard, linear)
        manifest["training_pool_sha256"] = digest(pool)
        manifest["standard_selection"] = "first 1000 linear records"
        (tmp / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "linear", "pool", "out"):
        parser.add_argument(name, type=Path)
    derive(**vars(parser.parse_args()))
