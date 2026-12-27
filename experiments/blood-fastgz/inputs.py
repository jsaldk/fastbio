"""Public synthetic input only. Fixed seeds make every byte reproducible."""
import gzip
import random
import struct
import zlib


def member(raw, bg=False, flags=0):
    c = zlib.compressobj(6, wbits=-15)
    payload = c.compress(raw) + c.flush()
    h = bytearray(b"\x1f\x8b\x08\x00" + bytes(5) + b"\xff")
    if bg:
        flags = 4
        h.extend(b"\x06\0BC\x02\0" + struct.pack("<H", len(payload)+25))
    elif flags & 4:
        h.extend(b"\x02\0ab")
    h[3] = flags
    if flags & 8:
        h.extend(b"file.bin\0")
    if flags & 16:
        h.extend(b"fixture\0")
    if flags & 2:
        h.extend(struct.pack("<H", zlib.crc32(h) & 65535))
    return h + payload + struct.pack("<II", zlib.crc32(raw), len(raw))


def stream(data, step, bg=False):
    return b"".join(member(data[i:i+step], bg) for i in range(0, len(data), step)) + (
        member(b"", bg) if bg or not data else b"")


def valid():
    for flags in range(32):
        yield member(b"member", flags=flags)
    for n in (0, 1, 65279, 65280, 65281, 1048575, 1048576, 1048577, 4194305):
        d = random.Random(n).randbytes(n)
        yield gzip.compress(d, compresslevel=n % 10, mtime=0)
        yield stream(d, 65280, True)
        yield stream(d, 1048576)
    yield member(b"first") + member(b"", True) + member(b"last", flags=30)


def invalid():
    d = member(b"hello world", flags=30)
    for i in range(len(d)):
        yield d[:i]
    for off in (0, 1, 2, -8, -4):
        bad = bytearray(d)
        bad[off] ^= 1
        yield bad
    yield d[:3] + b"\x20" + d[4:]
    yield d + b"x"
    yield d + d[:-1]
    yield d + b"\x1f\x8b\x08\x04" + bytes(6) + b"\xff\xff" + bytes(12)
