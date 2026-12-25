#!/usr/bin/env python3
"""Exercise installed release CLIs using deterministic, local synthetic files."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile

M = 1 << 20
TOOLS = ('seqtk-fast', 'ufasta-fast', 'fastgz', 'fastmanifest')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def equal(got, expected):
    if got != expected:
        first = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
                     min(len(got), len(expected)))
        raise ValueError(f'byte {first}, lengths {len(got)} vs {len(expected)}, '
                         f'{got[first:first+16]!r} vs {expected[first:first+16]!r}')


def run(argv, *, stdin=None, status=0, full=False, limit=None, diagnostic=None):
    def limits():
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if limit:
            resource.setrlimit(resource.RLIMIT_AS, (limit * M, limit * M))

    with tempfile.TemporaryFile() as output:
        with open('/dev/full', 'wb') if full else open(os.devnull, 'wb') as sink:
            proc = subprocess.run(argv, input=stdin, stdout=sink if full else output,
                                  stderr=subprocess.PIPE, timeout=20, preexec_fn=limits)
        rc = proc.returncode
        err = proc.stderr[:160].decode('utf-8', 'replace').strip()
        require(rc >= 0, f'signal {-rc} {err}')
        require(rc != 101 and b'panicked at' not in proc.stderr, f'panic {err}')
        if status is None:
            require(rc in (1, 2) and err, f'expected diagnosed rejection, exit {rc} {err}')
        else:
            require(rc == status, f'exit {rc}, expected {status} {err}')
        if diagnostic:
            require(diagnostic in err.lower(), f'wrong diagnostic {err!r}')
            require(output.tell() == 0, 'partial output on allocation failure')
        require(output.tell() <= 32 * M, 'oversized output')
        output.seek(0)
        return output.read()


def data(records, *, wrap=0, eol=b'\n', quality=False):
    chunks = []
    for name, body in records:
        step = wrap or len(body) or 1
        seq = eol.join(body[i:i+step] for i in range(0, len(body), step))
        chunks += [(b'@' if quality else b'>') + name, seq]
        if quality:
            chunks += [b'+', b'I' * len(body)]
    return eol.join(chunks) + (eol if chunks else b'')


def sequence_cases(test, directory, tool, binary):
    lengths = [1, 2, 3] + [n+d for n in (16, 32, 64, 128, 256, 512, 1024, 65536,
                                           M, 2*M) for d in (-1, 0, 1)]
    records = [(b'dup' if i % 3 == 0 else str(i).encode(),
                (b'AcgTN' * ((n + 4)//5))[:n]) for i, n in enumerate(lengths)]
    seqtk = tool == 'seqtk-fast'
    # seqtk normalizes CRLF. ufasta 0.0.3 one.cc uses getline and keeps
    # every CR, including internal wraps. Reconstruct this independently.
    crlf = data(records[:14], wrap=11, eol=b'\r\n')
    one = b''.join(b'>'+name+b'\r\n'+b''.join(
        body[i:i+11]+b'\r' for i in range(0, len(body), 11))+b'\n'
        for name, body in records[:14])
    cases = [('empty', b'', b''), ('single', b'>id\nN', b'>id\nN\n'),
             ('lengths', data(records), data(records)),
             ('wrapped-no-eol', data(records, wrap=79)[:-1], data(records)),
             ('crlf', crlf, data(records[:14]) if seqtk else one)]
    if seqtk:
        cases += [('crlf-fq', data(records[:14], quality=True, eol=b'\r\n'), data(records[:14])),
                  ('crlf-gzip', gzip.compress(crlf, mtime=0), data(records[:14])),
                  ('quality', data(records[:29], quality=True), data(records[:29])),
                  ('gzip', gzip.compress(data(records), mtime=0), data(records))]
    for n in (1, 4):
        args = ([binary, '-@', str(n), 'seq', '-A'] if seqtk else
                [binary, '--threads', str(n), '--simd', 'scalar' if n == 1 else 'auto', 'one'])
        for name, payload, expected in cases:
            path = directory / ('in.gz' if name.endswith('gzip') else 'in.fa')
            path.write_bytes(payload)
            test(f'{name}-{n}', lambda: equal(run([*args, path]), expected))
        stream = data(records[:17], wrap=17)
        test(f'pipe-{n}', lambda: equal(run([*args, '-'], stdin=stream), data(records[:17])))
        if seqtk:
            for name, payload in [('short-quality', b'@r\nABC\n+\n!!\n'),
                                  ('bad-gzip', gzip.compress(stream, mtime=0)[:-5])]:
                path = directory / ('bad.gz' if name == 'bad-gzip' else 'bad.fq')
                path.write_bytes(payload)
                test(f'{name}-{n}', lambda: run([*args, path], status=None), probe=True)
        if Path('/dev/full').exists():
            path = directory / 'out-test.fa'
            path.write_bytes(stream)
            test(f'full-{n}', lambda: run([*args, path], status=None, full=True))


def gzip_cases(test, directory, binary):
    raw = random.Random(273).randbytes(2*M+1)
    path = directory / 'in.gz'
    for n in (1, 4):
        args = [binary, '-p', str(n)]
        def roundtrip(payload, flags):
            wire = run([*args, '-c', *flags, '-'], stdin=payload)
            equal(gzip.decompress(wire), payload)
            path.write_bytes(wire)
            equal(run([*args, '-d', '-c', path]), payload)
        for size in (0, 1, 65535, 65536, 65537, M-1, M, M+1, 2*M+1):
            test(f'roundtrip-{size}-{n}', lambda: roundtrip(raw[:size], []))
        test(f'bgzf-{n}', lambda: roundtrip(raw, ['--bgzf']))
        prefix = gzip.compress(b'head', mtime=0) + gzip.compress(b'', mtime=0)
        wire = prefix + gzip.compress(raw, mtime=0)
        path.write_bytes(wire)
        test(f'concat-{n}', lambda: equal(run([*args, '-d', '-c', path]), b'head'+raw))
        for name, broken in [('truncated', wire[:-1]), ('crc', wire[:-8] +
                             bytes([wire[-8] ^ 1]) + wire[-7:])]:
            path.write_bytes(broken)
            test(f'{name}-{n}', lambda: run([*args, '-d', '-c', path], status=None))
            test(f'test-{name}-{n}', lambda: run([*args, '-t', path], status=None))
        if Path('/dev/full').exists():
            test(f'full-{n}', lambda: run([*args, '-c', '-'], stdin=b'x', full=True, status=None))
    def cleanup():
        path.write_bytes(wire[:-1])
        run([binary, '-d', path], status=None)
        require(path.read_bytes() == wire[:-1] and not path.with_suffix('').exists(),
                'input changed or partial file left behind')
    test('cleanup', cleanup)
    for n in (1, 4):
        for size in ('8M', str(2**64-1)):
            test(f'refuse-block-{n}-{size}', lambda: run(
                [binary, '-c', '-p', str(n), '-b', size, '-'],
                stdin=b'x', limit=12, status=1,
                diagnostic='out of memory' if size == '8M' else 'block size too large'))
    for cap in (96, 24):
        test(f'address-space-{cap}MiB', lambda: equal(gzip.decompress(
            run([binary, '-c', '-p', '1', '-b', '8M', '-'], stdin=raw, limit=cap)), raw),
             probe=True)


def manifest_cases(test, directory, binary):
    root = directory / 'tree'
    root.mkdir()
    contents = {'empty': b'', 'a b': b'a', 'tab\tand\nnewline': b'b',
                'café-🗂': b'c', 'a "quote"': b'd', 'back\\slash': b'e'}
    for name, payload in contents.items():
        (root / name).write_bytes(payload)
    (root / 'skip').symlink_to('empty')
    manifest = directory / 'manifest'
    def verify(blob, code):
        manifest.write_bytes(blob)
        run([binary, 'verify', manifest, root], status=code)
    for fmt in ('tsv', 'json'):
        args = [binary, 'hash', '--format', fmt, '--threads']
        blob = run([*args, '1', root])
        test(fmt+'-parallel', lambda: equal(run([*args, '4', root]), blob))
        test(fmt+'-verify', lambda: verify(blob, 0))
        (root / 'a b').write_bytes(b'z')
        test(fmt+'-same-size', lambda: verify(blob, 1))
        (root / 'a b').write_bytes(b'a')
        if fmt == 'tsv':
            lines = blob.splitlines(keepends=True)
            test('tsv-duplicate', lambda: verify(b''.join(lines[:1]+lines[1:2]+lines[1:]), 2))
    parsed = json.loads(blob)
    rows = parsed['files']
    def hashes():
        actual = [(row['relpath'], row['size'], row['sha256']) for row in rows]
        expected = [(k, len(v), hashlib.sha256(v).hexdigest()) for k, v in sorted(contents.items())]
        require(actual == expected, 'wrong order, paths, sizes or digests')
    test('independent-digests', hashes)
    test('escaped-unicode', lambda: verify(json.dumps(parsed).encode(), 0))
    def encode(files):
        return json.dumps(dict(parsed, files=files), ensure_ascii=False).encode()
    test('json-duplicate', lambda: verify(encode([dict(rows[0], size=999)] + rows), 2))
    test('json-overflow', lambda: verify(encode([dict(rows[0], size=rows[0]['size']+2**64)]
                                              + rows[1:]), 2))
    test('json-trailing', lambda: verify(blob+b'{}', 2))
    test('json-field', lambda: verify(blob.replace(b'"size":', b'"size":42,"size":', 1), 2))
    test('json-lone-surrogate', lambda: verify(json.dumps(parsed).encode().replace(
         b'\\ud83d\\uddc2', b'\\ud83d', 1), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin', type=Path, help='directory containing release executables')
    parser.add_argument('tools', nargs='*', help='default all four tools')
    args = parser.parse_args()
    total = failures = probes = 0
    for tool in args.tools or TOOLS:
        if tool not in TOOLS:
            parser.error('unknown tool '+tool)
        binary = ((args.bin or Path('tools') / tool / 'target/release') / tool).resolve()
        if not os.access(binary, os.X_OK):
            parser.error(f'missing executable {binary}')
        def test(name, fn, *, probe=False):
            nonlocal total, failures, probes
            probes += int(probe)
            total += int(not probe)
            try:
                fn()
            except (ValueError, OSError, EOFError, subprocess.TimeoutExpired) as exc:
                failures += int(not probe)
                print('PROBE' if probe else 'FAIL', tool, name, str(exc)[:220], flush=True)
            else:
                print('PROBE' if probe else 'PASS', tool, name, 'ok', flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            if tool == 'fastgz':
                gzip_cases(test, directory, binary)
            elif tool == 'fastmanifest':
                manifest_cases(test, directory, binary)
            else:
                sequence_cases(test, directory, tool, binary)
    print(f'RESULT {total} checks, {failures} failures, {probes} diagnostic probes')
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
