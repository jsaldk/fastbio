"""Make disjoint panels and a complete query versus the original 26 files."""
from pathlib import Path
import string

names = sorted(Path.cwd().glob("d??????.pdb"))
if len(names) != 26:
    raise ValueError(f"expected 26 chains, found {len(names)}")
Path("targets.tsv").write_bytes(b"".join(bytes(x) + b"\n" for x in names))
for part, subset in enumerate([names[::2], names[1::2], names]):
    with open(f"panel{part}.pdb","wb") as out:
        for name, letter in zip(subset, string.ascii_uppercase):
            records = [line for line in name.read_bytes().splitlines() if line.startswith(b"ATOM  ")]
            if not records or len({r[21:22] for r in records}) != 1:
                raise ValueError(name)
            for record in records:
                out.write(record[:21]+letter.encode()+record[22:]+b"\n")
            out.write(b"TER\n")
        out.write(b"END\n")
