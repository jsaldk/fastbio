"""Reproducible differential test of sentinel and output boundaries."""
from pathlib import Path
import random
import sys
import tempfile

from compare import invoke, oracle


def cases():
    rng = random.Random(631)
    for shift in range(64):
        # Put the next marker at each position in a vector, including
        # positions immediately before/after the full input block.
        yield b'>id\n' + b'A'*(262144-32+shift-5) + b'\n>next\r\nQ>\n'
    # Last file page and successive window boundaries, with and without LF.
    for boundary in (4096, 524288, 1048576):
        for delta in (-2, -1, 0, 1, 2):
            end = boundary + delta
            yield b'>h\n' + b'A'*(end-3)
            yield b'>' + b'x'*(end-1)
            yield b'>a\n' + b'K'*(end-4) + b'\n>id\r\nB'
            yield b'>a\n' + b'K'*(end-3) + b'>inline\n>next'
    for k in (0, 1, 15, 31, 32, 33, 8191, 8192, 8193, 131007, 131008,
              131009, 262143, 262144, 262145, 524289):
        yield b'>h\nA\n'*25000 + b'>' + b'A'*k + b'\ttext\nE\n>tail'
    # Each iteration can add four LF hits per byte lane. Exercise the
    # reduction, a true marker, and same-lane false positives across it.
    for spans in (62, 63, 64, 126, 127):
        for delta in (-1, 0, 1):
            n = spans*128 + delta
            yield b'>t\n' + b'\n'*n + b'>after\nB'
            yield b'>t\n' + b'\n'*n + b'A'*32 + b'>inline\n>after'
    # Cache hit on first 64 bytes, misses and continuation into pread.
    for available in (63, 64, 65, 4096):
        for length in (0, 1, 63, 64, 65, 8257):
            first = b'x'*(524288-available-2) + b'\n>'
            yield first + b'w'*length + b'\tignored\n' + b'A'*524288 + b'\n>z'
    yield b'>' + b'x'*64 + b'\n' + b'A'*1048577 + b'\n>two\nK'
    # Fill the 192 KiB staging area, then test direct writes near its limit.
    for delta in (-1, 0, 1):
        yield b'>t\nAA\n'*18000 + b'>' + b'A'*(196608-64+delta) + b'\nB'
    for _ in range(256):
        raw = bytearray(b'>start\n')
        for _ in range(rng.randrange(10, 300)):
            raw += rng.choice((b'', b'>', b'>id ', b'\r', b'\x00', b'>>'))
            raw += rng.randbytes(rng.randrange(192))
            raw += rng.choice((b'\n', b'\r\n', b'', b'\n\n'))
        yield bytes(raw)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'edge.fa'
        count = 0
        for raw in cases():
            path.write_bytes(raw)
            for header in (False, True):
                truth = oracle(raw, header)
                flags = ['-H', '-i'] if header else ['-i']
                for arg in sys.argv[1:]:
                    invoke([Path(arg).resolve(), *flags], path, truth)
                    count += 1
        if not count:
            raise SystemExit('supply one or more assembly executable paths')
        print(count, 'exact outputs')


if __name__ == '__main__':
    main()
