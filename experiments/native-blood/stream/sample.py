"""Derive the local replay inputs from the pinned MMseqs2 example only."""
import hashlib
from pathlib import Path
import re
import sys


def prepare(source, target):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '55d48bb7b86a6d275694e2f482307f772cc7ee0c9a6dacdbf4014a3443ac9809':
        raise ValueError('expected MMseqs2 8cc5ce367b5638c4306c2d7cfc652dd099a4643f examples/DB.fasta')
    starts = [m.start() for m in re.finditer(rb'(?m)^>', raw)] + [len(raw)]
    target.mkdir()
    with (target/'long.fa').open('xb') as long, (target/'wrapped.fa').open('xb') as wrapped:
        for i, j in zip(starts, starts[1:]):
            body = raw.index(b'\n', i, j) + 1
            residues = raw[body:j].replace(b'\n', b'')
            if len(residues) >= 1000:
                long.write(raw[i:j])
            wrapped.write(raw[i:body])
            for k in range(0, len(residues), 60):
                wrapped.write(residues[k:k+60] + b'\n')
    (target/'full.fa').write_bytes(raw)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
