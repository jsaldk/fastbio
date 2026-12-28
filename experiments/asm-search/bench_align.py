"""Paired CPU easy-search runs. Check original bytes before qualifying any timing."""
import argparse
import json
from itertools import zip_longest
import os
from pathlib import Path
import statistics
import subprocess as sp
import time
from bench import allocation, sha
from check_align import arguments, FIELDS


def compare(kind, query, target, out, programs, n, k, correction, repeats):
    out.mkdir()
    info = allocation(n)
    files = [query, target, *programs.values()]
    if kind == "ss":
        files += [programs[label].with_name(p) for label in ("asm", "baseline")
                  if label in programs for p in ("pdb3di", "foldseek-align")]
    def fingerprints():
        return {str(p):sha(p) for p in files}
    before = fingerprints()
    (out/"manifest.json").write_text(json.dumps(dict(**info, files=before,
        kind=kind, threads=n, top_k=k, correction=correction), indent=2))
    env = dict(os.environ, OMP_NUM_THREADS=str(n), CUDA_VISIBLE_DEVICES="")
    def run(label, i):
        exe = programs[label]
        prefix = out/f"{label}-{i}"
        path = prefix.with_suffix(".tsv")
        opt = [str(n), str(k), "15" if kind == "aa" else "30", str(correction)]
        assembly = label in ("asm", "baseline")
        if assembly:
            args = [query,target,*opt] if kind == "aa" else [*opt,query,target]
        else:
            args = ["easy-search", query, target, path, prefix.with_suffix(".tmp"),
                    *arguments(kind, n, k, correction)]
        with prefix.with_suffix(".log").open("xb") as log:
            stream = path.open("xb") if assembly else prefix.with_suffix(".stdout").open("xb")
            with stream:
                start = time.perf_counter_ns()
                with sp.Popen([exe,*args], stdout=stream, stderr=log, env=env) as p:
                    _, status, usage = os.wait4(p.pid, 0)
                    sec = (time.perf_counter_ns()-start)/1e9
                    p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode or not path.is_file():
            raise RuntimeError(f"{label} exited {p.returncode} " +
                               prefix.with_suffix(".log").read_text(errors="replace")[-500:] +
                               prefix.with_suffix(".stdout").read_text(errors="replace")[-500:]
                               if not assembly else f"{label} exited {p.returncode}, see {prefix}")
        record = dict(label=label, iteration=i, seconds=sec, peak_rss_kib=usage.ru_maxrss,
                      size=path.stat().st_size, sha256=sha(path), command=list(map(str,[exe,*args])))
        with (out/"runs.jsonl").open("a") as log:
            print(json.dumps(record), file=log)
        return record
    order = ["stock", "fastbio", "asm"]
    if "baseline" in programs:
        order.append("baseline")
    results = []
    old = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, info["cpus"][:n])
        for i in range(repeats+1):
            # Reverse adjacent pairs. Rotate each new pair to balance
            # launch positions for both assembly builds over four rounds.
            shift = 0 if i == 0 else (((i-1)//2) * (len(order)//2)) % len(order)
            sequence = order[shift:] + order[:shift]
            if i % 2 == 0:
                sequence.reverse()
            results.append({label:run(label,i) for label in sequence})
    finally:
        os.sched_setaffinity(0, old)
    if fingerprints() != before:
        raise RuntimeError("inputs changed")
    result = dict(kind=kind, threads=n, pairs=repeats, stats={})
    for label in order:
        records = [r[label] for r in results]
        data = out/f"{label}-0.tsv"
        with data.open("rb") as f:
            rows = sum(1 for _ in f)
        different = []
        for i in range(repeats+1):
            code = sp.run(["cmp","-s",out/"asm-0.tsv",out/f"{label}-{i}.tsv"]).returncode
            if code == 1:
                different.append(i)
            elif code:
                raise RuntimeError(f"cmp failed on {label} iteration {i}")
        same = bool(rows) and not different
        ratios = [r[label]["seconds"]/r["asm"]["seconds"] for r in results[1:]]
        entry = dict(ordered_bytes_match=same, rows=rows,
                     stable=len({r["sha256"] for r in records})==1,
                     median_s=statistics.median(r["seconds"] for r in records[1:]),
                     peak_rss_kib=max(r["peak_rss_kib"] for r in records),
                     ratio=statistics.median(ratios), sha256=records[0]["sha256"])
        if different:
            entry["different_iterations"] = different
            data = out/f"{label}-{different[0]}.tsv"
            # Keep memory proportional to one output record per side.
            fields = FIELDS.split(",")
            diffs = dict.fromkeys(fields, 0)
            first = None
            unmatched = malformed = 0
            with data.open("rb") as left, (out/"asm-0.tsv").open("rb") as right:
                for idx, (x, y) in enumerate(zip_longest(left, right)):
                    if x == y:
                        continue
                    if first is None:
                        first = idx
                        if os.getenv("SHOW_PUBLIC_EXAMPLE") == "1":
                            print("FIRST_DIFF",label,(x or b"")[:200],(y or b"")[:200],flush=True)
                    if x is None or y is None:
                        unmatched += 1
                        continue
                    a, b = x.split(b"\t"), y.split(b"\t")
                    if len(a) != len(fields) or len(b) != len(fields):
                        malformed += 1
                        continue
                    for name, lhs, rhs in zip(fields, a, b):
                        diffs[name] += lhs != rhs
            entry.update(first_different_record=first, unmatched_rows=unmatched, malformed_rows=malformed,
                         field_differences_by_position=diffs)
        result["stats"][label] = entry
    result["exact"] = all(x["ordered_bytes_match"] for x in result["stats"].values())
    result["qualified_2x"] = result["exact"] and min(result["stats"][l]["ratio"]
                                                  for l in ("stock","fastbio"))>=2
    (out/"summary.json").write_text(json.dumps(result, indent=2))
    print("CLI_REPORT",json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("aa","ss"))
    for name in ("query","target","output","stock","fastbio","asm"):
        p.add_argument(name, type=Path)
    p.add_argument("--baseline", type=Path, help="frozen assembly command in a separate build directory")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--top", type=int, default=300)
    p.add_argument("--correction", type=int, choices=(0,1), default=1)
    p.add_argument("--pairs", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.threads <= 256 or a.top<1 or a.pairs<2 or a.pairs%2:
        p.error("positive threads, nonzero K and an even number of measured pairs required")
    programs = {key:getattr(a,key).resolve(strict=True) for key in ("stock","fastbio","asm")}
    if len({sha(x) for x in programs.values()})!=3:
        p.error("require three distinct binaries")
    if a.baseline:
        programs["baseline"] = a.baseline.resolve(strict=True)
        def build_id(exe):
            siblings = ("pdb3di", "foldseek-align") if a.kind == "ss" else ()
            return (sha(exe), *(sha(exe.with_name(name)) for name in siblings))
        if build_id(programs["baseline"]) == build_id(programs["asm"]):
            p.error("baseline and candidate must be distinct builds")
    r = compare(a.kind,a.query.resolve(),a.target.resolve(),a.output.resolve(),programs,
                a.threads,a.top,a.correction,a.pairs)
    if a.baseline and not all(r["stats"][l]["ordered_bytes_match"] for l in ("asm","baseline")):
        raise SystemExit(4)
    if not r["exact"]:
        raise SystemExit(3)
