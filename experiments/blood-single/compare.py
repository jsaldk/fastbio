"""Build the three single commands, verify every byte and measure paired rounds."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess as sp
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROGRAMS = "stock", "blood", "backport"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(work):
    package = work / "single"
    shutil.copytree(HERE / "single", package)
    sp.run(["blood", "lint"], cwd=package, check=True)
    sp.run(["blood", "test"], cwd=package, check=True)
    sp.run(["blood", "build", "--release", "-o", work / "blood"], cwd=package, check=True)
    crate = work / "original"
    shutil.copytree(REPO / "tools/snap-fast", crate, ignore=shutil.ignore_patterns("target"))
    for v in ("stock", "backport"):
        if v == "backport":
            src = crate / "src/align.rs"
            raw = src.read_text()
            start = raw.index("pub fn collect_candidates_into(")
            end = raw.index("#[inline]\npub fn select_best_from_scored", start)
            src.write_text(raw[:start] + (HERE / "backport.rs").read_text() + "\n" + raw[end:])
            main = crate / "src/main.rs"
            raw = main.read_text()
            marker = "            let mut sam_buf = Vec::with_capacity(512 << 10);"
            if raw.count(marker) != 1:
                raise RuntimeError("single CPU entry point changed")
            raw = raw.replace(marker, "            let mut cache = align::Cache::new();\n" + marker)
            start = raw.index("align_encoded_cpu(", raw.index(marker))
            end = raw.index(";", start)
            main.write_text(raw[:start] + "cache.get(rec.seq, || " + raw[start:end] + ")" + raw[end:])
        sp.run(["cargo", "build", "--release"], cwd=crate,
               env=dict(os.environ, CARGO_TARGET_DIR=str(work / "target")), check=True)
        shutil.copy2(work / "target/release/snap-fast", work / v)


def trial(work, reads, name, repeat=3):
    (work / "in.fq").write_bytes(reads)
    output = work / "out.sam"
    cmd = "snap-fast single idx in.fq -o out.sam -t 1 --simd scalar"

    def run(v):
        output.unlink(missing_ok=True)
        t = time.perf_counter_ns()
        p = sp.run(cmd.split(), executable=work / v, capture_output=True, timeout=60, cwd=work)
        elapsed = time.perf_counter_ns() - t
        if p.returncode:
            raise RuntimeError(f"{v}: exit {p.returncode} {p.stderr[:500]!r}")
        return elapsed, (p.stdout, p.stderr, output.read_bytes())

    expected = run("stock")[1]
    sam = expected[2].splitlines()
    rows = [r.split(b"\t") for r in sam if not r.startswith(b"@")]
    mapped = [r for r in rows if int(r[1]) != 4]
    if not mapped or len(rows) != len(reads.splitlines()) // 4:
        raise ValueError(f"{name}: missing rows or zero mappings")

    def check(v):
        ns, result = run(v)
        for label, x, y in zip(("sam", "stdout", "stderr"), expected[2:] + expected[:2],
                               result[2:] + result[:2], strict=True):
            if x != y:
                mismatch = [i for i, (a, b) in enumerate(
                    itertools.zip_longest(x.splitlines(), y.splitlines(), fillvalue=b"")) if a != b]
                raise ValueError(f"{name} {v} {label}: {len(mismatch)} differences {mismatch[:3]!r}")
        return ns

    for v in PROGRAMS:
        check(v)
    if not repeat:
        reverse = sum(r[1] == b"16" for r in mapped)
        if not reverse:
            raise ValueError("orientation check did not exercise reverse output")
        print(f"Untimed {name}: {reverse} reverse rows verified")
        return
    # Also verify #65's unmodified CLI and record each implementation's
    # actual SIMD diagnostic. No header or payload filtering is allowed.
    cmd = cmd.removesuffix(" --simd scalar")
    automatic = {v: run(v)[1] for v in PROGRAMS}
    if len({(stdout, sam) for stdout, _, sam in automatic.values()}) != 1:
        raise ValueError(f"{name}: default-dispatch output mismatch")
    auto = dict(command=cmd, sam_sha256=digest(automatic["stock"][2]),
                stderr={v: result[1].decode() for v, result in automatic.items()})
    cmd += " --simd scalar"
    trials = [{v: check(v) for v in order} for _ in range(repeat)
              for order in itertools.permutations(PROGRAMS)]
    ms = {v: statistics.median(row[v] for row in trials) / 1e6 for v in PROGRAMS}
    info = dict(tool="snap-fast", case=name, command=cmd, reads=len(rows), mapped=len(mapped),
                reverse=sum(r[1] == b"16" for r in mapped),
                with_edits=sum(r[-1] != b"NM:i:0" for r in mapped),
                with_indels=sum(b"D" in r[5] or b"I" in r[5] for r in mapped),
                input_sha256=digest(reads), index_sha256=digest((work / "idx/snap_fast.idx").read_bytes()),
                sam_bytes=len(expected[2]), sam_sha256=digest(expected[2]), stderr=expected[1].decode(),
                automatic_untimed=auto, median_ms=ms, speedup={v: ms["stock"] / ms[v] for v in PROGRAMS}, samples_ns=trials)
    print("RECORD", json.dumps(info), flush=True)


def main():
    data = Path(sys.argv[1]).read_bytes()
    lines = data.splitlines(keepends=True)
    if not lines or len(lines) % 4:
        raise ValueError("expected four-line FASTQ")
    reference = b"".join(b">" + lines[i][1:].split()[0] + b"\n" + lines[i + 1]
                         for i in range(0, len(lines), 8))
    holdout = b"".join(b"".join(lines[i:i + 4]) for i in range(4, len(lines), 8))
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        build(work)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        (work / "ref.fa").write_bytes(reference)
        sp.run([work / "stock", "index", "ref.fa", "idx", "-t", "1", "--simd", "scalar"],
               cwd=work, check=True)
        trial(work, data, "complete")
        trial(work, holdout, "held-out records")
        # Keep the first complete occurrence of each held-out sequence.
        groups = holdout.splitlines(keepends=True)
        unique = {}
        for i in range(0, len(groups), 4):
            unique.setdefault(groups[i + 1], b"".join(groups[i:i + 4]))
        trial(work, b"".join(unique.values()), "distinct held-out sequences")
        # A separate, untimed check for reversed SAM bases and quality order.
        flip = bytes.maketrans(b"ACGT", b"TGCA")
        alternate = holdout.splitlines()
        for i in range(0, len(alternate), 4):
            alternate[i + 1] = alternate[i + 1][::-1].translate(flip)
            alternate[i + 3] = alternate[i + 3][::-1]
        trial(work, b"\n".join(alternate) + b"\n", "orientation check", repeat=0)


if __name__ == "__main__":
    main()
