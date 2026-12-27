"""Reconcile private campaign logs with one Slurm array's accounting."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import subprocess

from campaign import validate
from replay import repetitions


def read_accounting(text, array):
    records = {}
    for line in text.splitlines():
        if not line:
            continue
        job, state, exitcode, nodes, partition = line.split("|")
        m = re.fullmatch(re.escape(array) + r"_(\d+)", job)
        if m:
            index = int(m[1])
            if index in records:
                raise ValueError(f"duplicate accounting record for {job}")
            records[index] = (state, exitcode, nodes, partition)
    return records


def verify_case(entry, record, pin, array, idx, accounting):
    state, code, nodes, partition = accounting
    if state != "COMPLETED" or code != "0:0":
        return {"status": "unqualified"}
    if not nodes or not partition or "puma" in f"{nodes} {partition}".lower():
        raise ValueError("invalid allocation")
    for key, value in dict(plan_sha256=pin, array=array, task=idx, nodes=nodes,
                           partition=partition, tool=entry["tool"], case=entry["case"],
                           commits=entry["commits"], status="exact-case").items():
        if record.get(key) != value:
            raise ValueError(f"receipt mismatch in {key}")
    result = record["result"]
    if (result["exact"] is not True or result["tool"] != entry["tool"] or
            result["sha256"] != entry["sha256"] or result["outputs"]["code"] != 0 or
            {k: v[1] for k, v in result["inputs"].items() if v[1]} != entry["inputs"]):
        raise ValueError("receipt parity or provenance mismatch")
    arms = set(entry["programs"])
    rows = result["samples_ns"]
    if (Counter(tuple(row) for row in rows) != Counter(list(itertools.permutations(arms))*repetitions(arms))
            or any(type(t) is not int or t <= 0 for row in rows for t in row.values())):
        raise ValueError("incomplete or invalid paired trials")
    speed = {a: statistics.median(r["stock"]/r[a] for r in rows) for a in arms}
    if speed != result["speedup"]:
        raise ValueError("speedup differs from raw samples")
    return dict(status="exact-case", speedup=speed,
                median_ms={a: statistics.median(r[a] for r in rows)/1e6 for a in arms},
                peak_kib=result["max_rss_kib"])


def reconcile(plan, array, logs, accounting):
    rows = json.loads(plan)
    missing = validate(rows)
    pin = hashlib.sha256(plan).hexdigest()
    results = []
    for i, entry in enumerate(rows):
        line = dict(tool=entry["tool"], case=entry["case"], status="no-accounting")
        results.append(line)
        if i not in accounting:
            continue
        state, code, nodes, partition = accounting[i]
        job = f"{array}_{i}"
        line.update(id=job, state=state, exit_code=code, nodes=nodes, partition=partition,
                    status="unqualified")
        if state != "COMPLETED" or code != "0:0":
            continue
        try:
            record = json.loads((logs / (job+".log")).read_bytes())
            line.update(verify_case(entry, record, pin, array, i, accounting[i]))
            line["arms"] = sorted(entry["programs"])
        except (OSError, KeyError, TypeError, IndexError, ValueError, ArithmeticError) as err:
            line.update(status="invalid-receipt", reason=str(err))
    qualified = [r for r in results if r["status"] == "exact-case"]
    return dict(asm_pair_tools=sorted({r["tool"] for r in qualified if r["arms"] == ["asm", "stock"]}),
                four_way_tools=sorted({r["tool"] for r in qualified if len(r["arms"]) == 4}),
                cases=results, unplanned_tools=missing, exact_cases=len(qualified),
                tools_with_exact_cases=len({r["tool"] for r in qualified}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("array")
    p.add_argument("logs", type=Path)
    args = p.parse_args()
    if not re.fullmatch(r"[1-9][0-9]*", args.array):
        p.error("expected a Slurm array ID")
    data = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "--array", "-j", args.array,
         "--format=JobID,State,ExitCode,NodeList,Partition"], text=True)
    report = reconcile(args.plan.read_bytes(), args.array, args.logs, read_accounting(data, args.array))
    print(json.dumps(report))
    if report["exact_cases"] != len(report["cases"]):
        raise SystemExit(1)
