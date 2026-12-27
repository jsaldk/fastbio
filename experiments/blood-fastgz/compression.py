"""Whole-stream equality. A different DEFLATE representation disqualifies an arm."""
import gzip
import random
from pathlib import Path
import tempfile
import os
import sys
import struct
from qualify import invoke, measure, require


def args(level, block, bg, path):
    return ["-c", "-p", "1", f"-{level}", "-b", str(block)] + (["--bgzf"] if bg else []) + [path]


def validate(p, raw, bg):
    require(p.returncode == 0 and not p.stderr and gzip.decompress(p.stdout) == raw,
            (p.returncode, p.stderr[:200], len(raw)))
    if bg:
        pos = 0
        while pos < len(p.stdout):
            require(p.stdout[pos+12:pos+16] == b"BC\x02\0", "BC field")
            size = 1 + struct.unpack_from("<H", p.stdout, pos+16)[0]
            require(28 <= size <= 65536, size)
            require(len(gzip.decompress(p.stdout[pos:pos+size])) <= 65280, "oversize BGZF")
            pos += size
        require(pos == len(p.stdout) and p.stdout[-28:] == bytes.fromhex(
            "1f8b08040000000000ff0600424302001b0003000000000000000000"), "BGZF EOF")


def qualify(path, full):
    arms = {"stock": "./stock", "blood_zlib_rs": "./pack", "backport": "./reused"} if full else {}
    count = same = 0
    for level in range(1, 10):
        for block, bg in [(65280, True), (1048576, False)]:
            for n in (0, 1, block-1, block, block+1, 2*block+19):
                raw = random.Random(n).randbytes(n) if n <= block else (b"abcde"*n)[:n]
                name = path if n % 2 else "-"
                path.write_bytes(raw)
                data = None if name == path else raw
                a = args(level, block, bg, name)
                pure, _ = invoke("./native-pack", a, data)
                validate(pure, raw, bg)
                if full:
                    ref, _ = invoke(arms["stock"], a, data)
                    validate(ref, raw, bg)
                    same += pure.stdout == ref.stdout
                    for k in ("blood_zlib_rs", "backport"):
                        p, _ = invoke(arms[k], a, data)
                        require((p.returncode, p.stderr, p.stdout) == (0, b"", ref.stdout),
                                (k, level, block, n, p.returncode, p.stderr[:200]))
                count += 1
    print(f"encode: {count} pure Blood roundtrips", flush=True)
    if not full:
        return
    print(f"encode: {count} exact stock/shared codec/backport, pure Blood {same}/{count} identical", flush=True)
    if same == count:
        arms["blood"] = "./native-pack"
    raw = (b"2026-01-01 fixed log field=value\n" * 280000)[:(8 << 20)+17]
    path.write_bytes(raw)
    for level, block, bg in [(1, 1 << 20, False), (1, 4 << 20, False), (6, 65280, True)]:
        for pipe in (False, True):
            a = args(level, block, bg, "-" if pipe else path)
            data = raw if pipe else None
            p, _ = invoke("./stock", a, data)
            validate(p, raw, bg)
            measure(arms, f"level{level}-block{block}-{'pipe' if pipe else 'file'}", a, p.stdout, data)


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory() as d:
        qualify(Path(d)/"input.bin", "--full" in sys.argv)
