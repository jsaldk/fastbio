"""Make matching long and rewrapped views of a plain Swiss-Prot release."""
import hashlib
import json
from pathlib import Path
import sys


def derive(source, destination):
    digest = hashlib.sha256()
    count = kept = residues = 0
    destination.mkdir()
    with source.open('rb') as src, (destination/'long.fa').open('xb') as long, \
            (destination/'wrapped.fa').open('xb') as wrapped:
        line = src.readline()
        while line:
            if not line.startswith(b'>sp|') or not line.endswith(b'\n'):
                raise ValueError('expected reviewed Swiss-Prot FASTA')
            header = line
            digest.update(header)
            body = []
            line = src.readline()
            while line and not line.startswith(b'>'):
                digest.update(line)
                body.append(line)
                line = src.readline()
            seq = b''.join(x.rstrip(b'\r\n') for x in body)
            if not seq or not seq.isalpha():
                raise ValueError('empty or invalid protein')
            if len(seq) >= 1000:
                long.write(header)
                long.writelines(body)
                kept += 1
            wrapped.write(header.rstrip(b'\r\n') + b'\n')
            for pos in range(0, len(seq), 60):
                wrapped.write(seq[pos:pos+60] + b'\n')
            count += 1
            residues += len(seq)
    if not kept:
        raise ValueError('no long proteins')
    return dict(records=count, residues=residues, long_records=kept,
                input_sha256=digest.hexdigest(), wrap=60, minimum_length=1000)


if __name__ == '__main__':
    print(json.dumps(derive(Path(sys.argv[1]), Path(sys.argv[2]))))
