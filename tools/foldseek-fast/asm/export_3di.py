"""Export uncompressed Foldseek 3Di tokens as FASTA in the original index order."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
from itertools import count
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ALPHABET = b"ACDEFGHIKLMNPQRSTVWYX"


def export(prefix, output, uppercase=False):
    if not prefix.name.endswith("_ss"):
        raise ValueError("use the _ss prefix, not the amino acid database")
    kind = Path(f"{prefix}.dbtype").read_bytes()
    if len(kind) != 4 or int.from_bytes(kind, "little") & 0x8000FFFF:
        raise ValueError("expected an uncompressed Foldseek sequence database")
    with ExitStack() as stack:
        files, ends = [], []
        size = 0
        for i in count():
            name = prefix if prefix.is_file() else Path(f"{prefix}.{i}")
            if not name.is_file():
                break
            files.append(stack.enter_context(name.open("rb")))
            size += os.fstat(files[-1].fileno()).st_size
            ends.append(size)
            if name == prefix:
                break
        if not files:
            raise FileNotFoundError(prefix)
        index = stack.enter_context(Path(f"{prefix}.index").open("rb"))
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=output.parent))) / "tokens.fa"
        records = residues = 0
        with tmp.open("xb") as dest:
            for i, line in enumerate(index, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 3 or not all(f.isdigit() for f in fields):
                    raise ValueError(f"invalid index line {i}")
                key, pos, length = map(int, fields)
                if key > 0xFFFFFFFF or not length or pos + length > size:
                    raise ValueError(f"out of range index line {i}")
                raw = bytearray()
                while length:
                    shard = bisect_right(ends, pos)
                    src = files[shard]
                    src.seek(pos - (ends[shard - 1] if shard else 0))
                    take = min(length, ends[shard] - pos)
                    block = src.read(take)
                    if len(block) != take:
                        raise ValueError(f"short read for key {key}")
                    raw.extend(block)
                    pos += take
                    length -= take
                if raw[-1] != 0:
                    raise ValueError(f"missing terminator for key {key}")
                seq = b"".join(raw[:-1].split())
                upper = seq.upper()
                if not seq or upper.translate(None, ALPHABET):
                    raise ValueError(f"invalid 3Di tokens for key {key}")
                dest.write(b">" + fields[0] + b"\n" + (upper if uppercase else seq) + b"\n")
                records += 1
                residues += len(seq)
            if not records:
                raise ValueError("empty 3Di database")
        os.link(tmp, output)  # Only publish a complete file. Never replace another export.
    return records, residues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--uppercase", action="store_true", help="drop lower-case mask marks")
    args = parser.parse_args()
    n, residues = export(**vars(args))
    print(f"records={n} residues={residues}")
