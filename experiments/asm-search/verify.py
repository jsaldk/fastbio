"""Black-box test of both ELF programs against independent FastBio builds."""
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import tempfile

BIN = Path(sys.argv[1]).resolve()
THREADS = sorted({1, min(4, len(os.sched_getaffinity(0))), min(16, len(os.sched_getaffinity(0)))})
rng = random.Random(261228)


def fasta(path, records):
    with path.open("wb") as stream:
        for i, seq in enumerate(records):
            stream.write(f">id{i} record {i}\r\n".encode())
            stream.write(b"\r\n".join(seq[j:j+57] for j in range(0, len(seq), 57)))
            if i+1 != len(records):
                stream.write(b"\r\n")


def run(exe, args):
    return sp.check_output([exe, *map(str, args)], timeout=120)


def verify(tool, ref, q, t, k, floor, bias):
    args = [q, t, 1, k, floor, bias]
    expected = run(ref, args)
    for n in THREADS:
        args[2] = n
        actual = run(tool, args)
        if actual != expected:
            print(tool, args, file=sys.stderr)
            e = expected.splitlines()
            a = actual.splitlines()
            i = next((i for i, (x, y) in enumerate(zip(e, a)) if x != y), min(len(e), len(a)))
            raise AssertionError((i, e[i:i+1], a[i:i+1]))
    return len(expected.splitlines())


def suite(root, program, oracle):
    tool, ref = BIN / program, BIN / oracle
    q, t = root/"query.fa", root/"target.fa"
    cases = 0
    letters = b"ACDEFGHIKLMNPQRSTVWYXBJZOUacdefg"
    seqs = [bytes(rng.choices(letters, k=n)) for n in
            (1, 2, 3, 19, 20, 21, 31, 32, 33, 39, 40, 41, 63, 64, 65, 95, 96, 97,
             127, 128, 129, 159, 160, 161, 191, 192, 193, 223, 224, 225, 255, 256, 257)]
    seqs.extend([b"W"*510, b"A"*200, b"aaA", b"XXXX"])
    for inputs, targets in ((seqs, seqs[::-1]), ([b"AAAA", b"WWWW"], [b"A"]*23),
                            ([b"W"*33001], [b"WWW", b"WWW", b"HJIOX"])):
        fasta(q, inputs)
        fasta(t, targets)
        for k, floor, bias in [(999, 0, 0), (12, 0, 1), (2, 15, 1), (1, 30, 0), (0, 0, 1), (5, 255, 0)]:
            count = verify(tool, ref, q, t, k, floor, bias)
            if inputs is seqs and k == 999 and not count:
                raise AssertionError("empty positive control")
            cases += 1
        if inputs is seqs:
            for bias in (0, 1):
                verify(tool, ref, q, "=", 3, 255, bias)
                cases += 1
    # More than one output buffer, a single query split across all workers.
    fasta(q, [b"AAAA"])
    fasta(t, [b"AAAA"]*9000)
    if verify(tool, ref, q, t, 9000, 0, 0) != 9000:
        raise AssertionError("lost equal-score records")
    for bad in (b"", b"bad", b">\nA", b">x\n>y\nA", b">x\nA-A", b">x\nA\x00", b">x\nA>y\nK"):
        q.write_bytes(bad)
        r = sp.run([tool, q, t, "1", "1", "0", "0"], capture_output=True, timeout=5)
        if r.returncode != 2 or r.stdout:
            raise AssertionError((bad, r.returncode, r.stdout[:80]))
    print(program, "PASS", cases+1, "comparisons at thread counts", THREADS, "and 7 negative tests")


with tempfile.TemporaryDirectory() as d:
    suite(Path(d), "mmseqs-ungapped", "ref-aa")
    suite(Path(d), "foldseek-ungapped", "ref-ss")
