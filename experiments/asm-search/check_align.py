"""Ordered easy-search parity for the assembly experiments against FastBio."""
from pathlib import Path
import os
import random
import subprocess as sp
import sys
import tempfile
from structure.fixtures import chain

BIN = Path(sys.argv[1]).resolve() if __name__ == "__main__" else None
FIELDS = "query,target,nident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,cigar"


def arguments(kind, n, k, correction):
    return ["--threads", str(n), "--max-seqs", str(k), "--prefilter-mode", "1",
            "--min-ungapped-score", "15" if kind == "aa" else "30",
            "--comp-bias-corr", str(correction), "--mask", "0", "--format-output", FIELDS,
            "--gpu", "0", *(["--alignment-mode", "3", "-e", "0.001"] if kind == "aa" else
            ["--alignment-type", "2", "--sort-by-structure-bits", "0", "-e", "10"])]


def inputs(root):
    rng = random.Random(261228)
    letters = "ACDEFGHIKLMNPQRSTVWY"
    records = ["".join(rng.choices(letters, k=n)) for n in (33, 75, 120, 157, 256, 321, 515)]
    def emit(file, seqs):
        file.write_text("".join(f">sp|{file.stem}{i}|SYNTHETIC test\r\n" + "\r\n".join(
            seq[j:j+61] for j in range(0, len(seq), 61)) + "\r\n" for i, seq in enumerate(seqs)))
        return file
    q = emit(root/"q.fa", records + records[:1]*27)
    t = emit(root/"t.fa", [variant for s in records[::-1]
             for variant in (s, s[:14] + "FWVRC" + s[14:], s[3:-3], s[:16] + s[21:], s)])
    u, v = root/"query.pdb", root/"target.pdb"
    u.write_text(chain(55, "A") + chain(43, "B") + "END\n")
    v.write_text(chain(55, "A") + chain(35, "B") + chain(72, "C", True) + "END\n")
    return [("aa", q, t), ("ss", u, v)]


def compare(folder):
    failures = 0
    for kind, q, t in inputs(folder):
        tool = "mmseqs" if kind == "aa" else "foldseek"
        asm = "mmseqs-align" if kind == "aa" else "foldseek-pdb"
        for corr in (0, 1):
            k = 12
            out = folder/f"{kind}-{corr}.tsv"
            tmp = folder/f"{kind}-{corr}.tmp"
            sp.run([BIN/(tool+"-fast"), "easy-search", q, t, out, tmp,
                    *arguments(kind, 1, k, corr)], check=True, timeout=60)
            expected = out.read_bytes()
            if not expected:
                raise RuntimeError("empty positive control")
            for base in (BIN, BIN/"tiny-align"):
                for n in sorted({1, min(4, len(os.sched_getaffinity(0)))}):
                    opts = [str(n), str(k), "15" if kind == "aa" else "30", str(corr)]
                    args = [q,t,*opts] if kind == "aa" else [*opts,q,t]
                    actual = sp.check_output([base/asm, *args], timeout=60)
                    label = (asm, corr, n, base.name)
                    e, a = expected.splitlines(), actual.splitlines()
                    if actual != expected:
                        i = next((i for i, (x, y) in enumerate(zip(e, a)) if x != y), min(len(e), len(a)))
                        print("DIFF", label, len(e), len(a), i, e[i:i+1], a[i:i+1], flush=True)
                        failures += 1
                    else:
                        print("PASS CLI", label, len(e), "ordered rows", len(expected), "bytes", flush=True)
    # Pair validation must reject extra/missing records, swapped IDs,
    # different lengths and a mismatch beyond a complete query batch.
    ss, aa = folder/"tokens.fa", folder/"amino.fa"
    ss.write_text("".join(f">chain{i}\n" + "W"*44 + "\n" for i in range(37)))
    for bad in [ss.read_text().replace("chain36","chain18"),
                ss.read_text().replace("W"*44, "W"*43, 1),
                ss.read_text()+">end\nAA\n", ss.read_text().rsplit(">",1)[0]]:
        aa.write_text(bad)
        for qaa, taa in ((aa,ss),(ss,aa)):
            r = sp.run([BIN/"tiny-align"/"foldseek-align",ss,ss,"2","1","30","0",qaa,taa],
                       capture_output=True, timeout=15)
            if r.returncode != 2:
                raise RuntimeError(f"unmatched pair returned {r.returncode}")
    print("PASS 8 paired alphabet rejection checks",flush=True)
    if failures:
        raise AssertionError(f"{failures} full-command mismatches")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        compare(Path(work))
