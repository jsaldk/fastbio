"""Cross-check sizes and natural-sort on synthetic ASCII records and boundary cases.

Usage: python3 check_commands.py ./sizes ./natural-sort ./ufasta-fast ./seqkit-fast
"""
import argparse
import collections
import os
from pathlib import Path
import random
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sizes', 'natural_sort', 'ufasta', 'seqkit'):
        parser.add_argument(name, type=Path)
    opt = parser.parse_args()
    sizes, sort, ufasta, seqkit = [str(p.resolve(strict=True)) for p in vars(opt).values()]
    rng = random.Random(574003)
    counts = collections.Counter()
    errors = []

    def run(cmd, sink=subprocess.PIPE):
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=sink,
                                stderr=subprocess.PIPE, timeout=30)
        return result.returncode, result.stdout, result.stderr

    def compare(label, kind, cmd, ref):
        a = run(cmd)
        b = run(ref)
        counts[kind] += 1
        if a != b or a[0]:
            pos = next((i for i, (x, y) in enumerate(zip(a[1], b[1])) if x != y),
                       min(len(a[1]), len(b[1])))
            errors.append((label, kind, cmd[1:-1], 'offset', pos,
                           [(s, len(o), o[pos:pos+28], e[:70]) for s, o, e in (a, b)]))

    def status(label, cmd, expected, sink=subprocess.PIPE):
        s, out, err = run(cmd, sink)
        counts['status'] += 1
        if s != expected or out or err:
            errors.append((label, s, 'expected', expected, len(out or b''), err[:70]))

    def check(label, data, do_sizes=True, do_sort=True):
        f.write_bytes(data)
        if do_sizes:
            for flags in ([], ['-i'], ['-H'], ['-H', '-i'], ['-i', '-H']):
                compare(label, 'sizes', [sizes, *flags, f],
                        [ufasta, '-j', '1', 'sizes', *flags, f])
        if do_sort:
            compare(label, 'sort', [sort, f], [seqkit, 'sort', '-N', '-j', '1', f])

    def records(keys):
        return b''.join(b'>' + key + b' serial=' + str(i).encode() + b'\n'
                        + b'X' * (1 + i % 127) + b'\n' for i, key in enumerate(keys))

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'fixture with spaces.fa'
        for i, sample in enumerate([
            b'', b'>', b'>\n', b'>id\r\n', b'>\n\n', b'>x\n>y\n>z',
            b'>\x00\nX\n>\x00\x00\nXX', b'>x\r\nX\r\n>y\nX',
            b'>1\t1\nX\n>1\r2\nXX\n>1 3\nXXX\n', b'>id\nX\x00X',
            b'>x\nX>X\n>y\nX', b'>b\r\nX\r\n>a\r\nX\r',
        ]):
            check(f'tiny-{i}', sample)
        for i, sample in enumerate([
            b'no header\nXXX', b'\n\r\n>z\nX\n\nX\n', b'pre>amble\n>x\nXXX\nX\r\nX',
            b'>1\n\nX\r\nX\n\n>2\nXX\n', b'\x00>id\r\n>k\nXX\n>k\n',
        ]):
            check(f'multiline-{i}', sample, do_sort=False)

        # Serial fields distinguish equal keys. Collisions include
        # embedded NUL, long numeric runs and saturated prefix ranks.
        keys = [b'', b'0', b'00', b'\x00', b'2', b'02', b'2.1', b'2.01',
                b'2:0', b'2/9', b'!', b'~', b'>', b'\v', b'\f', b' ', b'\t']
        for n in (1, 7, 8, 9, 15, 16, 17, 253, 254, 255, 256, 263, 264, 265, 4096):
            keys.extend(b'k' + c*n + tail for c in (b'0', b'9') for tail in (b'0',b'01',b'1x',b'x'))
        keys *= 5
        rng.shuffle(keys)
        check('saturated',records(keys))
        check('duplicates',records([b'99']*4097))
        check('shared-digits',records([b'common999'+k for k in (b'9',b'0',b'1',b'01',b'',b'/',b':')]*103))
        alphabet = b'000123456789:;/!~_XYZ\t\x00\x0b\x0c\r '
        for n in (1,2,3,7,8,9,15,16,17,31,32,33,255,256,257,2047,2048,2049,8193):
            random_keys = [bytes(rng.choices(alphabet,k=rng.randrange(57))) for _ in range(n)]
            check(f'odd-{n}', records(random_keys))
        for n in [59,60,61,119,120,121,4094,4095,4096,4097,65536]:
            check(f'wrap-{n}', b'>z\r\n'+b'X'*n+b'\r\n>a\r\n'+b'X'*n)
        M = 1 << 20
        for n in [M-66,M-65,M-64,M-63,M-62,M-1,M,M+1,2*M+31]:
            check(f'header-{n}',b'>b'+b'9'*n+b'\nXXX\n>a\nX\n')
        # End a mapping exactly at a page boundary. Exercise bodies and
        # headers where the final 16-byte vector has no following newline.
        for n in (15, 16, 17, 4095, 4096, 4097, 8192, 65536):
            check(f'eof-header-{n}', b'>' + b'9'*(n-1))
            check(f'eof-body-{n}', b'>z\n' + b'X'*(n-3))
        # Punctuation and control bytes are literal except line delimiters.
        ascii_keys = [b'K' + bytes([i]) + b'09' for i in range(128) if i not in (10,13)]
        rng.shuffle(ascii_keys)
        check('ascii-keys',records(ascii_keys))
        for n in (7, 8, 15, 16, 17, 255, 264, 4095):
            keys = [b'a' * n + b'0123456789' + tail for tail in
                    (b'',b'0',b'/0',b'/',b':',b'00',b'.',b'11',b'123',b'\x00')]
            check(f'numeric-rollback-{n}', records(keys[::-1]*3))
        check('large-body', b'>z\n' + b'X'*(8*M+7) + b'\n>a\nX')
        check('buffer-flush', b'>a\nX\n' * 262145)
        check('capacity', b'>x\nX\n'*M, do_sizes=False)
        f.write_bytes(b'>x\nX\n'*(M+1))
        status('over-capacity',[sort,f],64)
        f.write_bytes(b'>1\nX\nX\n')
        status('multiline-sort',[sort,f],64)
        for prog in (sort, sizes):
            f.write_bytes(b'\x1f\x8bsynthetic')
            status('compressed',[prog,f],64)
            status('arity',[prog],64)
            status('multi-file',[prog,f,f],64)
            status('directory',[prog,d],64)
            ref = [seqkit, 'sort', '-N', '-j', '1'] if prog==sort else [ufasta, '-j','1','sizes']
            missing = Path(d)/'missing.fa'
            def failure(label, path, sink=subprocess.PIPE):
                a, b = run([prog,path],sink), run([*ref,path],sink)
                counts['error_parity'] += 1
                if a != b or a[0]!=1:
                    errors.append((label,prog,a,b))
            failure('missing',missing)
            for n in (1, 2**20+201):
                f.write_bytes(b'>a\n'+b'X'*n+b'\n')
                with open('/dev/full','wb') as sink:
                    failure('write-error',f,sink)
                read_end, write_end = os.pipe()
                os.close(read_end)
                try:
                    failure('closed-pipe',f,write_end)
                finally:
                    os.close(write_end)
    print(dict(counts), 'mismatches',len(errors))
    for failure in errors[:20]:
        print(failure)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
