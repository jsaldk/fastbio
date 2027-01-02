"""Differential checks only. These generated inputs must not enter timing summaries."""
from pathlib import Path
import os
import random
import tempfile

from bench import run


def rows():
    for length in (1, 2, 3, 5, 6, 7, 8, 39, 40, 61, 62, 63, 64, 65, 66, 127, 128, 129):
        for motif in ("A", "AC", "TGC", "ACGT", "NN", "agcgctag"):
            yield (motif * length)[:length]
        yield "A" * 75 + "N" * length + "T" * 72
    rng = random.Random(5544)
    for _ in range(5000):
        pool = rng.choice(("ACGT", "AAAAC", "CG", "ACGTN", "A", "TGTGTGA",
                           "AACCT", "GATTC" + "A" * 16))
        yield "".join(rng.choices(pool, k=rng.randrange(1, 370)))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        data = list(rows())
        raw = "".join(f">r{i} name\r\n{s}\r\n" for i, s in enumerate(data))
        (cwd / "in.fa").write_bytes(raw.rstrip().encode())
        args = ["--program", "dustmasker", "-in", "in.fa", "-t", "1"]
        _, reference = run([os.environ["STOCK"], *args], cwd)
        if reference[0].count(b">") != len(data):
            raise ValueError("stock skipped records")
        for arm in ("BLOOD_BIN", "BACKPORT"):
            _, result = run([os.environ[arm], "blastmask", *args], cwd)
            if result != reference:
                for i, (a, b) in enumerate(zip(reference[0].split(b">"), result[0].split(b">"))):
                    if a != b:
                        raise ValueError(f"{arm} mismatch at record {i}: {a!r} vs {b!r}")
                raise ValueError(f"{arm} output size or stderr mismatch")
        print(f"Generated regression records passed: {len(data)}")
