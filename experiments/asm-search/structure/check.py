"""Compare both emitted files to the in-tree FMA pipeline including names."""
import hashlib
from pathlib import Path
import subprocess as sp
import sys
import tempfile

from fixtures import chain

base = Path(sys.argv[1]).resolve()
binary = base / "pdb3di"
ref = base / "ref-pdb3di"


def compare(paths, root):
    root.mkdir()
    aa, ss = root/"aa.fa", root/"ss.fa"
    ra, rs = root/"ref.aa", root/"ref.ss"
    sp.run([ref, ra, rs, *paths], check=True)
    sp.run([binary, aa, ss, *paths], check=True)
    for actual, expected in ((aa, ra), (ss, rs)):
        a, b = actual.read_bytes(), expected.read_bytes()
        if a != b:
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise ValueError(f"{actual.name}: byte {i}, assembly={a[i:i+32]!r}, expected={b[i:i+32]!r}")
        if not a:
            raise ValueError("empty positive control")
        print(actual.name, "records", a.count(b">"), "bytes", len(a),
              "sha256", hashlib.sha256(a).hexdigest())
    # Existing paths may never be clobbered.
    if sp.run([binary, aa, ss, *paths], capture_output=True).returncode != 2:
        raise ValueError("failed exclusive-create check")
    if aa.read_bytes() != ra.read_bytes() or ss.read_bytes() != rs.read_bytes():
        raise ValueError("existing file changed")


with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    if len(sys.argv) > 2:
        compare([Path(p) for p in sys.argv[2:]], root/"real")
    else:
        fixtures = []
        for n in (4, 5, 6, 7, 8, 11, 33, 65, 92, 250):
            p = root/f"case{n}.pdb"
            p.write_text("TITLE     Example\n" + chain(n, "A") + "END")
            fixtures.append(p)
        p = root/"many.ent"
        p.write_bytes(("MODEL        1\n" + chain(43, "A", True) +
                       chain(77, "B") + "ENDMDL\nEND\n").replace("\n", "\r\n").encode())
        fixtures.append(p)
        p = root/"split.pdb"
        p.write_text("REMARK " + "x"*65512 + "\n" + chain(43, " ") + "END")
        fixtures.append(p)
        # Move LF and CRLF across SIMD and refill boundaries.
        for n in (30,31,32,33,62,63,64,65,88,89,120,121,65534,65535,65536):
            p = root/f"boundary{n}.pdb"
            p.write_bytes(b"REMARK".ljust(n,b"x")+b"\r\n"+chain(8,"A").encode()+b"END")
            fixtures.append(p)
        compare(fixtures, root/"test")
        for i, data in enumerate(("", "ATOM\n", "ATOM  " + " "*60, chain(3, "X"),
                                  "MODEL        1\n" + chain(4, "A") + "ENDMDL\nMODEL        2\n")):
            p = root/f"bad{i}.pdb"
            p.write_text(data)
            rc = sp.run([binary, root/f"a{i}", root/f"s{i}", p], capture_output=True).returncode
            if rc != 2:
                raise ValueError(f"unexpected status {rc} for {p.name}")
        print("PASS 28 encoded chains, paired AA/3Di, 5 rejected inputs, no clobber")
