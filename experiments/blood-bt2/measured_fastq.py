"""Supplementary same-index FASTQ self-search with observed quality strings."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

from compare import HERE, ROLES, build, compare, digest, single_end

SHA = "5e498448a002f539149523d2ce2e5342ec031a48829d0c713924d782aa1fa5f3"
URL = ("https://raw.githubusercontent.com/ctglab/isoworm/"
       "bc7ec483ba62cf36dbb2a943517b01e4d2fca4a7/results/polyA/fastq/"
       "SRR14510134/SRR14510134_fastq_1_clean.fq")


def prepare(raw):
    """Choose by sequence alone before running any implementation."""
    if digest(raw) != SHA:
        raise ValueError("unexpected FASTQ source digest")
    lines = raw.splitlines(keepends=True)
    records = [lines[i:i+4] for i in range(0, len(lines), 4)]
    seqs = []
    for name, sequence, sep, qual in records:
        if (not name.startswith(b"@") or sep != b"+\n" or set(sequence[:-1]) - set(b"ACGT")
                or not qual.endswith(b"\n") or len(qual) != len(sequence)):
            raise ValueError("unsupported four-line FASTQ")
        seqs.append(sequence[:-1])
    # Keep every original sequence, including duplicates. Numeric contig IDs
    # are unique even when several reads have the same input name.
    ref = b"".join(b">r%d\n" % i + seq + b"\n" for i, seq in enumerate(seqs))
    joined = b"\0".join(seqs)
    reverse = joined.translate(bytes.maketrans(b"ACGT", b"TGCA"))[::-1]
    included = []
    excluded = Counter()
    for i, seq in enumerate(seqs):
        if len(seq) < 22:
            excluded["below_22_bases"] += 1
        # The input's own contig contributes exactly one forward hit.
        # Search again at first + 1 so that overlapping occurrences count.
        elif seq in reverse or joined.find(seq, joined.find(seq) + 1) != -1:
            excluded["multiple_exact_matches"] += 1
        else:
            included.append(i)
    reads = b"".join(b"".join(records[i]) for i in included)
    qualities = [records[i][3][:-1] for i in included]
    details = dict(source_url=URL, source_sha256=SHA, records=len(records),
                   reference_records=len(seqs), reference_bases=sum(map(len, seqs)),
                   unique_sequences=len(set(seqs)), selected=len(included),
                   excluded=dict(excluded), assigned_qualities=0,
                   original_quality_strings=len(qualities), distinct_qualities=len(set(qualities)),
                   quality_sha256=digest(b"\n".join(qualities) + b"\n"),
                   selected_sha256=digest(reads), reference_sha256=digest(ref))
    return ref, reads, details


def diagnose(work, ref, raw, reads, exact=False):
    with TemporaryDirectory(dir=work) as trial:
        folder = Path(trial)
        sp.run([work / "stock", "build", "--threads", "1", "-q", ref, "idx"],
               cwd=folder, check=True, timeout=600)
        cmd = "bowtie2-fast -p 1 -x idx -U in.fq -S out.sam".split()
        if exact:
            cmd.extend(["--score-min", "L,0,0"])
        out = folder / "out.sam"
        (folder / "in.fq").write_bytes(raw)
        cp = sp.run(cmd, executable=work / "blood", cwd=folder, capture_output=True, timeout=60)
        if cp.returncode == 0 or out.exists():
            raise RuntimeError("expected rejection before writing SAM on the full FASTQ")
        (folder / "in.fq").write_bytes(reads)
        qualities = reads.splitlines()[3::4]
        report = {"command": " ".join(cmd), "full_fastq_blood_rejected": True, "profiles": {}}
        expected = None
        for role in ROLES:
            cp = sp.run(cmd, executable=work / role, cwd=folder, capture_output=True,
                        timeout=60, check=True)
            data = dict(stdout=cp.stdout, stderr=cp.stderr, sam=out.read_bytes())
            out.unlink()
            rows = [r.split(b"\t") for r in data["sam"].splitlines() if not r.startswith(b"@")]
            if len(rows) != len(qualities):
                raise RuntimeError("unexpected SAM size")
            if expected is None:
                expected, stock = data, rows
            mismatch = Counter()
            for a, b in zip(stock, rows):
                if a != b:
                    mismatch["rows"] += 1
                    for j, field in enumerate(("QNAME", "FLAG", "RNAME", "POS", "MAPQ", "CIGAR",
                                               "RNEXT", "PNEXT", "TLEN", "SEQ", "QUAL")):
                        if a[j] != b[j]:
                            mismatch[field] += 1
                    if a[11:] != b[11:]:
                        mismatch["tags"] += 1
            same_quality = sum(q == row[10] for q, row in zip(qualities, rows))
            report["profiles"][role] = dict(
                match={k: v == expected[k] for k, v in data.items()},
                sha256={k: digest(v) for k, v in data.items()},
                quality_preserved=same_quality, mismatches=dict(mismatch))
        report["matched"] = all(all(metric["match"].values()) and
                                metric["quality_preserved"] == len(qualities)
                                for metric in report["profiles"].values())
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fastq", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("provide a fresh output")
    raw = args.fastq.read_bytes()
    reference, reads, info = prepare(raw)
    os.environ.update(BLOOD_TOOLCHAIN="local", BLOOD_CPU="x86-64-v3")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        result = build(work)
        result["source_sha256"] = {
            str(f.relative_to(HERE)): digest(f.read_bytes()) for f in
            [Path(__file__).resolve(), HERE / "compare.py", HERE / "backport.rs", HERE / "exact.rs",
             *sorted((HERE / "native").glob("*.blood"))]
        }
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        ref = work / "all.fa"
        ref.write_bytes(reference)
        result["fixture"] = info
        result["build"] = compare(work, ref, 2)
        result["diagnostics"] = diagnose(work, ref, raw, reads)
        if result["diagnostics"]["matched"]:
            result["timing"] = single_end(work, ref, reads, 2, True)
        result["exact_diagnostics"] = diagnose(work, ref, raw, reads, exact=True)
        if result["exact_diagnostics"]["matched"]:
            result["exact_timing"] = single_end(work, ref, reads, 2, True, exact=True)
        if digest(args.fastq.read_bytes()) != SHA:
            raise RuntimeError("input changed")
        with args.output.open("x") as f:
            print(json.dumps(result, indent=2), file=f)
        print("MEASURED", json.dumps(result))
        if not result["exact_diagnostics"]["matched"]:
            raise SystemExit("exact-score FASTQ mismatch; skipped timing")
        if not result["diagnostics"]["matched"]:
            print("Default scoring mismatch; no default timing. See diagnostics in receipt.")


if __name__ == "__main__":
    main()
