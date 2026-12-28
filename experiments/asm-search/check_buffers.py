"""Exercise scratch growth, short windows and writes crossing 64 KiB."""
from pathlib import Path
import os
import random
import subprocess as sp
import sys
import tempfile


def check(root, work):
    rng = random.Random(261228)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    seq = "".join(rng.choices(alphabet, k=417))
    q, t = work/"q.fa", work/"t.fa"
    variants = [seq[:k] for k in (47, 159, 87, 417, 77, 94)]
    q.write_text("".join(f">q{i}\r\n{s}\r\n" for i,s in enumerate(variants + [seq[:47]]*59)))
    # Force growth of the ID arena and split delimiters inside the buffer.
    huge_id = "z"*65540
    t.write_text("".join(f">t{i}\n{s}\n" for i,s in enumerate(variants)) + f">{huge_id}\n{seq}")
    for command in ("mmseqs-align", "foldseek-align"):
        def args(threads, k):
            opts = [q, t, str(threads), str(k), "15", "0"]
            return opts if command == "mmseqs-align" else [*opts, q, t]
        baseline = root/"baseline"/command
        expected = sp.check_output([baseline, *args(1,7)], timeout=45)
        if huge_id.encode() not in expected or len(expected) < 65536:
            raise AssertionError("missing long-ID control")
        for build in (root, root/"tiny-align"):
            for n in sorted({1, min(4,len(os.sched_getaffinity(0)))}):
                exe = build/command
                actual = sp.check_output([exe, *args(n,7)], timeout=45)
                if actual != expected:
                    raise AssertionError((exe,n,len(expected),len(actual)))
                if sp.check_output([exe, *args(n,0)], timeout=30):
                    raise AssertionError("unexpected rows for zero K")
                with open("/dev/full", "wb") as full:
                    r = sp.run([exe, *args(n,7)], stdout=full, stderr=sp.PIPE, timeout=30)
                if r.returncode != 2:
                    raise AssertionError("missing write failure")
        print("PASS buffer boundaries", command, len(expected), "bytes", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(sys.argv[1]).resolve(), Path(work))
