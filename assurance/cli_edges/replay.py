#!/usr/bin/env python3
"""Replay tiny FASTQ prefixes through seqtk and exercise the output oracle."""
import argparse
import hashlib
import itertools
from pathlib import Path
import subprocess
import sys

# Two different records share the same name. The third has the same payload
# as the first and a different name. The middle record has a wrapped form.
ROWS = ((b'dup', b'A'), (b'dup', b'cGN'), (b'end', b'A'))


def wire(trace):
    chunks = []
    for token in trace:
        name, seq = ROWS[token]
        nl = b'\n' if token == 1 else b'\r\n'
        chunks.append(nl.join((b'@'+name, seq, b'+', b'I'*len(seq), b'')))
    return b''.join(chunks)


def expected(trace):
    return b''.join(b'>'+ROWS[t][0]+b'\n'+ROWS[t][1]+b'\n' for t in trace)


def classify(output):
    if not output.endswith(b'\n') or b'\r' in output:
        return 'newline'
    rows = []
    for line in output[:-1].split(b'\n'):
        if line.startswith(b'>'):
            rows.append((line[1:], b''))
        elif rows and line:
            rows[-1] = (rows[-1][0], rows[-1][1]+line)
        else:
            return 'syntax'
    if len(rows) != len(ROWS):
        return 'count'
    if tuple(rows) != ROWS:
        return 'order' if sorted(rows) == sorted(ROWS) else 'content'
    return None


def fixtures():
    clean = expected((0, 1, 2))
    yield 'clean', None, clean
    yield 'wrapped', None, clean.replace(b'cGN', b'cG\nN')
    yield 'swapped', 'order', expected((1, 0, 2))
    yield 'missing', 'count', expected((0, 2))
    yield 'duplicate', 'count', expected((0, 1, 1, 2))
    yield 'corrupt', 'content', clean.replace(b'cGN', b'cAN')
    yield 'stray-cr', 'newline', clean.replace(b'A\n', b'A\r\n', 1)


def replay(binary, upstream=False):
    failures = 0
    count = 0
    for workers in ((1,) if upstream else (1, 4)):
        command = [binary] if upstream else [binary, '-@', str(workers)]
        for size in range(4):
            for trace in itertools.product(range(len(ROWS)), repeat=size):
                proc = subprocess.run([*command, 'seq', '-A', '-'], input=wire(trace),
                                      capture_output=True, timeout=10)
                count += 1
                got = proc.stdout
                digest = hashlib.sha256(got).hexdigest()
                label = ''.join(map(str, trace)) or '-'
                print('TRACE', workers, label, proc.returncode, digest)
                if proc.returncode or got != expected(trace):
                    if not failures:
                        print('First mismatch', workers, trace, proc.returncode,
                              got[:100], proc.stderr[:100], file=sys.stderr)
                    failures += 1
    print(f'REPLAY {count} prefixes, {failures} failures')
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--oracle', action='store_true', help='read one control on stdin')
    mode.add_argument('--controls', action='store_true', help='test the control oracle')
    mode.add_argument('--fixtures', type=Path, help='create a new control directory')
    mode.add_argument('--seqtk-fast', type=Path)
    mode.add_argument('--upstream', type=Path, help='optional stock seqtk 1.1')
    args = parser.parse_args()
    if args.oracle:
        raw = sys.stdin.buffer.read(4097)
        fault = 'size' if len(raw) > 4096 else classify(raw)
        print('FAIL '+fault if fault else 'PASS')
        return int(bool(fault))
    if args.fixtures:
        args.fixtures.mkdir()
        for name, _, raw in fixtures():
            (args.fixtures / name).write_bytes(raw)
        return 0
    if args.controls:
        for name, fault, raw in fixtures():
            if classify(raw) != fault:
                raise SystemExit('unexpected verdict on '+name)
        print('CONTROLS two valid and five faulty representations distinguished')
        return 0
    return replay((args.upstream or args.seqtk_fast).resolve(), bool(args.upstream))


if __name__ == '__main__':
    sys.exit(main())
