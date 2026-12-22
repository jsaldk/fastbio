"""Replay shared CUDA lane code locally, or check a built CUDA library on hardware."""
import ctypes as c
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
I32, U8 = c.c_int32, c.c_uint8


def compare(lib, symbol):
    f = getattr(c.CDLL(str(lib)), symbol)
    f.argtypes = [c.POINTER(U8), c.c_int, c.c_int, c.c_int, c.POINTER(I32), c.POINTER(I32)]
    f.restype = c.c_int
    source = (HERE.parent / "src/matrices.rs").read_text().split("pub const BLOSUM62:")[1]
    lut = list(map(int, re.findall(r"-?\d+", source.split("scores_i32: [")[1].split("]")[0])))
    if len(lut) != 576:
        raise ValueError("could not read BLOSUM62 in Rust storage order")
    rng = random.Random(93817)
    cases = pairs = 0
    for table in (lut, [rng.randrange(-11, 12) for _ in range(576)]):
        matrix = (I32 * 576)(*table)
        for width in (1, 2, 31, 32, 33, 63, 64, 65, 154, 215, 251, 319, 1025):
            for m, n in ((2, 5), (3, 3), (11, 2), (51, 1)):
                # Cover GAP, EXT, unknown, all-gap and terminal-gap sequences.
                rows = [bytes(rng.randrange(25) for _ in range(width)) for _ in range(m*n)]
                rows[0] = bytes([23]) * width
                rows[1] = bytes([22]) * width
                if m >= 3:
                    rows[2] = bytes([24, 23]) * (width // 2) + bytes(width % 2)
                if m >= 4:
                    rows[3] = bytes([23]) + rows[3][1:-1] + bytes([23]) if width > 1 else b"\x17"
                buf = (U8 * (n*m*width)).from_buffer_copy(b"".join(rows))
                count = n*m*(m-1)//2
                out = (I32 * (count * 2 + 1))(*([-912345] * (count * 2 + 1)))
                rc = f(buf, n, m, width, matrix, out)
                if rc or out[-1] != -912345:
                    raise RuntimeError(f"status or overwrite at {n=} {m=} {width=} {rc=}")
                p = 0
                for t in range(n):
                    for i in range(m):
                        for j in range(i+1, m):
                            score = aligned = 0
                            for a, b in zip(rows[t*m+i], rows[t*m+j]):
                                if max(a, b) < 23:
                                    score += table[a*24+b]
                                    aligned += 1
                            if out[2*p:2*p+2] != [score, aligned]:
                                raise ValueError(f"incorrect result at {n=} {m=} {width=} {t=} {i=} {j=}")
                            p += 1
                cases += 1
                pairs += p

    for n, m, width in ((0, 3, 1), (1, 1, 1), (1, 52, 1), (1, 2, 0), (1, 2, 2**21),
                         (2**20, 51, 512)):
        if f(buf, n, m, width, matrix, out) != -1:
            raise ValueError("invalid shape accepted")
    matrix[0] = 2**31 - 1
    if f(buf, 1, 2, 64, matrix, out) != -1 or f(None, 1, 2, 64, matrix, out) != -1:
        raise ValueError("invalid input accepted")
    print(f"{symbol} passed {cases} cases, {pairs} exact score/count pairs and 8 rejection checks")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        compare(Path(sys.argv[1]).resolve(), "jet2_cuda_pairs_v1")
    elif len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "host.so"
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
                            "-x", "c++", "-DJET2_HOST_REPLAY", "-shared", "-fPIC",
                            str(HERE / "pairs.cu"), "-o", str(lib)], check=True)
            compare(lib, "jet2_host_replay")
    else:
        sys.exit("usage: python3 cuda/check_pairs.py [path/to/libjet2_pairs.so]")
