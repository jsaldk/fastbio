"""Check the Blood executable with a separate direct binary64 scan oracle."""
import argparse
import random
import struct
import subprocess
import sys

MAX = sys.float_info.max
SPECIAL = [0.0, -0.0, 5e-324, -5e-324, MAX, -MAX, 1.0, 1.0, -1.0,
           float('nan'), -float('nan'), float('inf'), -float('inf')]


def cases():
    rng = random.Random(7731)
    for n in (1, 2, 3, 15, 16, 17, 18, 19, 32, 63, 128):
        size = n * (n - 1) // 2
        for dist in ([1.0] * size, [rng.choice(SPECIAL) for _ in range(size)],
                     [rng.random() for _ in range(size)]):
            masks = [bytes(n), bytes([1]) * n]
            # Expire the whole first row's tie cache, then reactivate it.
            masks += [bytes(int(i in (0, n - 1)) for i in range(n)), masks[1]]
            masks += [bytes(rng.getrandbits(1) for _ in range(n)) for _ in range(8)]
            yield n, dist, masks


def packed(n, dist, masks):
    return (struct.pack('<QQ', n, len(masks)) + struct.pack(f'<{len(dist)}d', *dist)
            + b''.join(masks))


def expected(n, dist, masks):
    matrix = [[0.0] * n for _ in range(n)]
    stream = iter(dist)
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i][j] = matrix[j][i] = next(stream)
    out = bytearray()
    for active in masks:
        for i in range(n):
            pos, score = 0, MAX
            if active[i]:
                for step in range(1, n):
                    j = (i + step) % n
                    if active[j] and matrix[i][j] < score:
                        pos, score = j, matrix[i][j]
            out.extend(struct.pack('<Qd', pos, score))
    return bytes(out)


def check(program):
    count = records = 0
    for n, dist, masks in cases():
        payload = packed(n, dist, masks)
        actual = subprocess.check_output([program], input=payload, timeout=30)
        if actual != expected(n, dist, masks):
            raise SystemExit(f'byte mismatch at case {count}, n={n}')
        count += 1
        records += len(masks) * n
    for data in (b'', struct.pack('<QQ', 0, 1), struct.pack('<QQ', 2, 0),
                 struct.pack('<QQ', 1, 1) + b'\x02', payload[:-1], payload + b'!'):
        p = subprocess.run([program], input=data, stdout=subprocess.DEVNULL, timeout=30)
        if p.returncode != 2:
            raise SystemExit(f'malformed input returned {p.returncode}, expected 2')
    print(f'{count} cases, {records} records identical, 6 malformed inputs rejected')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program')
    check(parser.parse_args().program)
