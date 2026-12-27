#!/usr/bin/env python3
"""Compare standalone mode 1 assembly with the FastBio CPU scoring reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess as sp
import time


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def allocation(n):
    e = os.environ
    host = socket.gethostname()
    def short(s):
        return s.split(".")[0].lower()
    cpus = sorted(os.sched_getaffinity(0))
    if n > len(cpus):
        raise ValueError("insufficient CPU affinity")
    slurm, sge = e.get("SLURM_JOB_ID"), e.get("JOB_ID")
    if slurm and sge:
        raise ValueError("mixed scheduler records")
    fields = [host, e.get("SLURM_JOB_PARTITION", ""), e.get("QUEUE", "")]
    excluded = e.get("EXCLUDE_HOST", "").strip().lower()
    if slurm:
        if e.get("SLURM_JOB_NUM_NODES") != "1" or e.get("SLURM_NTASKS") != "1":
            raise ValueError("require one Slurm node and task")
        if n > int(e["SLURM_CPUS_PER_TASK"]) or short(e["SLURM_JOB_NODELIST"]) != short(host):
            raise ValueError("Slurm allocation does not match local host or CPUs")
        fields.append(e["SLURM_JOB_NODELIST"])
    if sge:
        entries = [s.split() for s in Path(e["PE_HOSTFILE"]).read_text().splitlines() if s.strip()]
        slots = int(e["NSLOTS"])
        if (e.get("NHOSTS", "1") != "1" or {short(x[0]) for x in entries} != {short(host)}
                or sum(int(x[1]) for x in entries) != slots or slots < n):
            raise ValueError("require sufficient SGE slots on this host")
        fields.extend(x[0] for x in entries)
    if (slurm or sge) and not excluded:
        raise ValueError("set EXCLUDE_HOST to the reserved hostname fragment")
    if excluded and any(excluded in field.lower() for field in fields):
        raise ValueError("excluded placement")
    return dict(host=host, cpus=cpus, slurm=slurm, sge=sge)


def invoke(exe, args, dst, cpus):
    env = dict(os.environ, OMP_NUM_THREADS=str(len(cpus)), CUDA_VISIBLE_DEVICES="")
    old = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cpus)
        with dst.open("xb") as out, dst.with_suffix(".log").open("xb") as log:
            command = [str(exe), *args]
            start = time.perf_counter_ns()
            with sp.Popen(command, stdout=out, stderr=log, env=env) as p:
                _, status, usage = os.wait4(p.pid, 0)
                elapsed = time.perf_counter_ns() - start
                p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                raise RuntimeError(f"{exe} exited {p.returncode}, see {log.name}")
    finally:
        os.sched_setaffinity(0, old)
    return dict(command=command, elapsed_s=elapsed/1e9, peak_rss_kib=usage.ru_maxrss or None,
                sha256=sha(dst), bytes=dst.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alphabet", choices=("aa", "ss"))
    for name in ("queries", "target", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--bin", type=Path, default=Path(__file__).resolve().parent / "build")
    a = parser.parse_args()
    if (a.rounds < 2 or a.rounds % 2 or min(a.threads) < 1 or max(a.threads) > 256
            or sorted(set(a.threads)) != a.threads or a.threads[0] != 1):
        parser.error("use even rounds and increasing thread counts starting with 1")
    info = allocation(max(a.threads))
    seq = a.alphabet == "aa"
    exe = {"ref": a.bin / ("ref-" + a.alphabet),
           "asm": a.bin / ("mmseqs-ungapped" if seq else "foldseek-ungapped")}
    inputs = [a.queries, a.target, *exe.values()]
    before = {str(p.resolve()): sha(p) for p in inputs}
    a.out.mkdir()
    (a.out / "manifest.json").write_text(json.dumps(dict(**info, sha256=before), indent=2))
    fixed, summary = None, {}
    with (a.out / "records.jsonl").open("x") as stream:
        for n in a.threads:
            times = {key: [] for key in exe}
            ns = info["cpus"][:n]
            for i in range(a.rounds + 1):
                order = ("ref", "asm") if not i or i % 2 else ("asm", "ref")
                for name in order:
                    path = a.out / f"{n}-{i}-{name}.tsv"
                    argv = [str(a.queries.resolve()), str(a.target.resolve()), str(n),
                            "300", "15" if seq else "30", "1"]
                    run = invoke(exe[name].resolve(), argv, path, ns)
                    if fixed is None:
                        if not run["bytes"]:
                            raise RuntimeError("empty reference, choose queries with known hits")
                        fixed = path
                    match = sp.run(["cmp", "-s", str(fixed), str(path)]).returncode == 0
                    print(json.dumps(dict(**run, arm=name, threads=n, round=i,
                                          cpus=ns, identical=match)), file=stream, flush=True)
                    if not match:
                        raise RuntimeError(f"byte mismatch or comparison error: {fixed} vs {path}")
                    if i:
                        times[name].append(run["elapsed_s"])
            ratios = [r/s for r, s in zip(times["ref"], times["asm"])]
            summary[n] = dict(median_s={k: statistics.median(v) for k,v in times.items()},
                              median_paired_ratio=statistics.median(ratios),
                              wins=sum(x > 1 for x in ratios), rounds=a.rounds,
                              wins_both_orders=all(statistics.median(ratios[j::2]) > 1 for j in (0,1)))
    if before != {str(p.resolve()): sha(p) for p in inputs}:
        raise RuntimeError("input or executable changed")
    result = json.dumps(dict(scope="ungapped retrieval only", summary=summary), indent=2)
    (a.out / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
