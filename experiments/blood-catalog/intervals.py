"""Independent byte oracles, failure checks and pinned, single-CPU ASM replay."""
import gzip
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from replay import run

PROFILES = {
    "bed": ("bedtools-fast", "merge -i", "in.bed"),
    "mask": ("blastfmt-fast", "--program convert2blastmask -masking_algorithm dust "
             "-masking_options default -outfmt interval -in", "in.fa"),
}


def merge_oracle(rows):
    # Stock compares expanded insertion bounds, then restores the raw
    # input for singleton groups. The first member fixes the group start.
    merged = []
    active = None
    for chrom, start, end in rows:
        left, right = (max(0, start-1), end+1) if start == end else (start, end)
        if active and active[0] == chrom and left <= active[2]:
            active = (chrom, active[1], max(active[2], right))
            merged[-1] = active
        else:
            active = (chrom, left, right)
            merged.append((chrom, start, end))
    return render(merged)


def render(rows):
    return b"".join(b"%s\t%d\t%d\n" % tuple(row) for row in rows)


def mask_oracle(records):
    return b"".join(b"%d - %d\n" % (m.start(), m.end()-1)
                    for record in records for m in re.finditer(rb"[a-z]+", record))


def fasta(records, width):
    return b"".join(b">row%d\n" % i + b"".join(seq[j:j+width]+b"\n"
                    for j in range(0, len(seq), width)) for i, seq in enumerate(records))


def valid(mode):
    rng = random.Random(273)
    for i, n in enumerate((1, 2, 9, 10, 15, 16, 17, 100, 4095, 4096, 4097, 65537)):
        if mode == "bed":
            rows = [(b"a", 1, 9), (b"a", 1, 3), (b"a", 9, 10), (b"a", 13, 17),
                    (b"aa", 0, 2147483647), (b"b"*n, 123, 1234)]
            for _ in range(80):
                start = rng.randrange(1024)
                rows.append((rng.choice([b"chr1", b"chr10", b"chr2"]), start, start+rng.randrange(1, 32)))
            rows.sort(key=lambda t: t[:2])
            payload, expected = render(rows), merge_oracle(rows)
        else:
            records = [b"a", b"x"*n, b"Z"*n, b"aB"*n,
                       b"AAaaaBBBb", bytes(rng.choices(b"AbCdeFg", k=n))]
            payload, expected = fasta(records, 1 + 7*i), mask_oracle(records)
        yield payload, expected
        yield payload[:-1], expected
    if mode == "bed":
        yield b"c\t0\t0\nc\t0\t0\nc\t9\t9\nc\t10\t10\nc\t19\t19", b"c\t0\t1\nc\t8\t11\nc\t19\t19\n"
        yield (b"x\t10\t10\nx\t11\t12\nx\t17\t18\nx\t19\t19\n"
               b"x\t2147483647\t2147483647\nx\t2147483647\t2147483647",
               b"x\t9\t12\nx\t17\t20\nx\t2147483646\t2147483648\n")
        for _ in range(10):
            rows = []
            for _ in range(150):
                start = rng.randrange(2000)
                rows.append((b"chr1", start, start+rng.choice([0, 0, 1, 2, 8])))
            rows.sort(key=lambda t: t[:2])
            yield render(rows), merge_oracle(rows)
    if mode == "mask":
        yield b">title\nAAAA\n", b""


def check(mode, programs, argv):
    bad = {
        "bed": [b"c\t3\t5\nc\t2\t4", b"b\t0\t3\na\t1\t3", b"aa\t0\t2\na\t0\t2",
                b"c\t1\t0", b"c\t1\t2\tx", b"c\t0\t2147483648", b"\t0\t1",
                b"c\t01\t2", b"c\t0\t03", b"c\t-1\t1", b"c\t1\t2\r\n", b"c\t1\t",
                b"c\t0\t1\nc\t2\t3\nbroken", b"x y\t0\t1", b"x\t1\t2\n\n"],
        "mask": [b"seq\nabc", b">\na", b">a\n", b">a", b">a\nA1\n", b">a\na>b\nz",
                 b">a\na\n>b\n>c\nA", b">a\nabc\n>b\nXYZ\n!", b">a\nA\r\n"],
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"input"
        cases = [(src, 0, out) for src, out in valid(mode)]
        cases.extend((src, 1, b"") for src in bad[mode])
        for binary in programs.values():
            for i, (src, code, out) in enumerate(cases):
                path.write_bytes(src)
                proc = subprocess.run([binary, *argv, path], capture_output=True, timeout=5)
                if (proc.returncode, proc.stdout, proc.stderr) != (code, out, b""):
                    raise ValueError((binary.name, i, proc.returncode, len(proc.stdout), len(out),
                                      proc.stdout[:80], proc.stderr[:120]))
            for args in [[], ["--unknown", *argv[1:], path], [*argv, path, path]]:
                p = subprocess.run([binary, *args], capture_output=True, timeout=5)
                if (p.returncode, p.stdout, p.stderr) != (2, b"", b""):
                    raise ValueError((binary.name, "unexpected CLI behavior"))
    print("CHECK", mode, len(cases)+3, "cases per candidate passed", flush=True)


def prepare(root, mode, large=False):
    if large:
        with gzip.open(root/'snps.bed.gz', 'rb') as f:
            rows = [(c, int(a), int(b)) for c, a, b, *_ in
                    (line.split() for line in f if not line.startswith((b'#', b'track ', b'browser ')))]
        rows.sort(key=lambda t: t[:2])
        if len(rows) != 800000:
            raise ValueError("unexpected SNP input")
        print("SNP rows", len(rows), "zero", sum(a == b for _, a, b in rows),
              "inverted", sum(a > b for _, a, b in rows), flush=True)
        return render(rows), merge_oracle(rows)
    if mode == "bed":
        # Convert 1-based inclusive GFF bounds to half-open BED. Preserve duplicates.
        rows = []
        for line in (root/"hg19.gff").read_bytes().splitlines():
            chrom, _, feature, start, end, *_ = line.split(b"\t")
            if feature != b"gene":
                raise ValueError(feature)
            rows.append((chrom, int(start)-1, int(end)))
        rows.sort(key=lambda t: t[:2])
        if len(rows) != 4302:
            raise ValueError("unexpected annotation count")
        return render(rows), merge_oracle(rows)
    # Ungap each aligned row independently. Preserve case, order and strand.
    records = [line.split()[6].replace(b"-", b"")
               for line in (root/"mm9.maf").read_bytes().splitlines() if line.startswith(b"s ")]
    if len(records) != 270 or sum(map(len, records)) != 29374:
        raise ValueError("unexpected alignment rows")
    return fasta(records, 60), mask_oracle(records)


def main(root):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.environ.update(OMP_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    for mode, large in (("bed", False), ("mask", False), ("bed", True)):
        tool, flags, name = PROFILES[mode]
        args = flags.split()
        candidates = dict(asm=root/(mode+"-asm"))
        if not large:
            check(mode, candidates, args)
        stock = root/tool/"bin"/tool
        payload, expected = prepare(root, mode, large)
        with tempfile.TemporaryDirectory() as d:
            fixture = Path(d)
            (fixture/name).write_bytes(payload)
            reference = subprocess.run([stock, *args, name], cwd=d, capture_output=True,
                                       timeout=20, check=True)
            if not expected or reference.stdout != expected or reference.stderr:
                off = next((i for i, (a, b) in enumerate(zip(reference.stdout, expected))
                            if a != b), min(len(reference.stdout), len(expected)))
                span = slice(max(0, off - 40), off + 72)
                raise ValueError((tool, "stock disagrees with oracle", off, reference.stderr[:120],
                                  reference.stdout[span], expected[span]))
            result = run(tool, dict(stock=stock, **candidates), args+[name], fixture)
            result.update(source="snps.bed.gz" if large else ("hg19.gff" if mode == "bed" else "mm9.maf"),
                          argv=args+[name], input_bytes=len(payload),
                          output_lines=expected.count(b"\n"), output_bytes=len(expected))
            print("PROFILE", tool, result["output_lines"], result["speedup"], flush=True)
            print("INTERVAL", json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
