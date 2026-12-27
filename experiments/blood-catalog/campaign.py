"""One private case per Slurm array task. No submission or data downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import subprocess

from replay import run
from verify import catalog

ARMS = {"stock", "blood", "backport"}


def validate(rows):
    allowed = {r["tool"] for r in catalog()}
    if not isinstance(rows, list) or not rows:
        raise ValueError("need a nonempty case list")
    seen = set()
    for r in rows:
        if r["tool"] not in allowed:
            raise ValueError("unfeatured tool")
        key = (r["tool"], r["case"])
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", r["case"]) or key in seen:
            raise ValueError("invalid or duplicate case")
        seen.add(key)
        if r["data_kind"] != "real" or not r["source"].strip() or not r["inputs"]:
            raise ValueError("identify real inputs")
        if not isinstance(r["argv"], list) or not all(isinstance(a, str) for a in r["argv"]):
            raise ValueError("expected an argument list")
        arms = set(r["programs"])
        if arms not in ({"stock", "asm"}, ARMS, ARMS | {"asm"}):
            raise ValueError("expected stock and ASM, or a complete legacy comparison")
        if any(set(r[field]) != arms for field in ("programs", "sha256", "commits")):
            raise ValueError("missing or unexpected arm")
        if not all(Path(p).is_absolute() for p in [r["fixture"], *r["programs"].values()]):
            raise ValueError("use absolute paths on the worker")
        for field, n in (("inputs", 64), ("sha256", 64), ("commits", 40)):
            if any(not re.fullmatch("[0-9a-f]{%d}" % n, h) for h in r[field].values()):
                raise ValueError(f"invalid {field} pin")
    return sorted(allowed - {k[0] for k in seen})


def allocation(env, host):
    keys = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID")
    if not all(re.fullmatch(r"[0-9]+", env.get(k, "")) for k in keys):
        raise ValueError("Slurm array allocation required")
    nodes = env.get("SLURM_JOB_NODELIST", "")
    partition = env.get("SLURM_JOB_PARTITION", "")
    if not nodes or not partition or "puma" in f"{host} {nodes} {partition}".lower():
        raise ValueError("expected a known non-Puma allocation")
    return dict(job=env[keys[0]], array=env[keys[1]], task=int(env[keys[2]]),
                host=host, nodes=nodes, partition=partition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--pin")
    parser.add_argument("--timeout", type=int, default=600)
    a = parser.parse_args()
    data = a.cases.read_bytes()
    pin = hashlib.sha256(data).hexdigest()
    rows = json.loads(data)
    missing = validate(rows)
    if a.check:
        print(json.dumps(dict(plan_sha256=pin, array=f"0-{len(rows)-1}", missing=missing)))
        return
    if pin != a.pin:
        raise ValueError("plan changed")
    receipt = allocation(os.environ, os.uname().nodename)
    row = rows[receipt["task"]]
    receipt.update(tool=row["tool"], case=row["case"], commits=row["commits"], plan_sha256=pin,
                   cpus=sorted(os.sched_getaffinity(0)))
    try:
        result = run(row["tool"], {k: Path(v) for k, v in row["programs"].items()},
                     row["argv"], Path(row["fixture"]), seconds=a.timeout,
                     pins=row["sha256"], corpus=row["inputs"])
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        print(json.dumps(dict(receipt, status="failed", reason=str(e))), flush=True)
        return 1
    print(json.dumps(dict(receipt, status="exact-case", result=result)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
