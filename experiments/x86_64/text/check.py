"""Replay the synthetic text fixtures through a Linux x86-64 assembly fast path."""
import argparse
import collections
import ctypes as c
import hashlib
import json
import random
from pathlib import Path
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MISS = c.c_size_t(-1).value


def edges(fn):
    # Every ASCII value at either edge, non-ASCII and malformed fallback, empty fields.
    extra = [b'', b' ', b'\x00', b'\t\n', b'\xc3\xa6', b'a\xc2', b'\xe1\x80\xff', b'\xff']
    fields = [bytes([x]) + b'X' + bytes([x]) for x in range(256)] + extra
    for op in range(6):
        for s in fields:
            capacity = len(s) * (3 if op == 4 else 1)
            buf = c.create_string_buffer(b'#' * (2+capacity))
            n = fn(s, len(s), c.byref(buf, 1), op)
            if s.isascii() or op == 4:
                output = (s.decode('utf8','replace').encode() if op == 4 else
                          (s.strip(),s.lstrip(),s.rstrip(),s.lower(),s,
                           s.decode('ascii').strip().encode('ascii'))[op])
                want = b'#' + output + b'#' * (capacity - len(output) + 1)
                if n != len(output) or buf.raw[:-1] != want:
                    raise ValueError((s, op, n))
            elif n != MISS or buf.raw[:-1] != b'#' * (2+capacity):
                raise ValueError('unsupported field modified caller storage')
    rng = random.Random(21765)
    for i in range(165536):
        s = i.to_bytes(2,'little') if i<65536 else rng.randbytes(rng.randrange(65))
        expect = s.decode('utf8','replace').encode()
        buf = c.create_string_buffer(b'#' * (2+3*len(s)))
        n = fn(s, len(s), c.byref(buf,1), 4)
        if n!=len(expect) or buf.raw[:-1] != b'#'+expect+b'#'*(3*len(s)-n+1):
            raise ValueError((i, s, n))
    return len(fields) * 6 + 165536


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--screen', type=Path, default=HERE.parents[1] / 'blood/text')
    parser.add_argument('--receipts', type=Path, nargs=2)
    args = parser.parse_args()
    sys.path.insert(0, str(args.screen.resolve()))
    import screen
    if args.output.exists():
        parser.error('choose a fresh output file')
    rows = list(screen.inventory(args.repo))
    previous = []
    if args.receipts:
        previous = [{r['tool']: r['trial'] for r in json.loads(p.read_text())['rows']} for p in args.receipts]
    counts = collections.Counter(row['operation'] for row in rows)
    print('sites', counts, flush=True)
    records, fallbacks, total = [], 0, 0
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work) / 'fields.so'
        sp.run(['cc', '-shared', '-nostdlib', '-fPIC', HERE / 'fields.S', '-o', lib], check=True)
        fn = c.CDLL(str(lib)).fb_field
        fn.argtypes = [c.c_char_p, c.c_size_t, c.c_void_p, c.c_uint]
        fn.restype = c.c_size_t
        edge_count = edges(fn)
        buf = c.create_string_buffer(3*256)
        for row in rows:
            if not row['operation']:
                continue
            py = row['operation'] == 'strip'
            op = 5 if py else screen.NAMES.index(row['operation'])
            mode = 0 if py else op
            data = []
            for run, size in enumerate((16384, 32768)):
                fields = screen.fixture(args.repo, row, size)
                reference = screen.py_reference(fields, mode)
                frame = bytes([mode]) + b''.join(bytes([len(s)]) + s for s in fields)
                actual = bytearray()
                misses = 0
                for s, want in zip(fields, reference, strict=True):
                    n = fn(s, len(s), buf, op)
                    if n == MISS or n > len(s)*(3 if op == 4 else 1):
                        raise ValueError('unexpected fallback or oversized output')
                    value = buf.raw[:n]
                    if value != want:
                        raise ValueError((row['tool'], s, value, want))
                    actual.extend(len(value).to_bytes(2, 'little'))
                    actual.extend(value)
                trial = dict(fields=size, input_sha256=hashlib.sha256(frame).hexdigest(),
                             output_sha256=hashlib.sha256(actual).hexdigest())
                if previous:
                    prior = previous[run][row['tool']]
                    if any(prior[k] != v for k, v in trial.items()):
                        raise ValueError('prior digest mismatch for ' + row['tool'])
                data.append(dict(**trial, fallbacks=misses))
                total += size
                fallbacks += misses
            records.append(dict(tool=row['tool'], operation=row['operation'], trials=data))
    out = dict(sites=len(rows), operations=counts, exclusions=[x['tool'] for x in rows if not x['operation']],
               field_checks=total, fallbacks=fallbacks, edge_checks=edge_count,
               assembly_sha256=hashlib.sha256((HERE / 'fields.S').read_bytes()).hexdigest(), records=records)
    print({k:v for k,v in out.items() if k != 'records'})
    with args.output.open('x') as f:
        json.dump(out, f, separators=(',', ':'))
        f.write('\n')


if __name__ == '__main__':
    main()
