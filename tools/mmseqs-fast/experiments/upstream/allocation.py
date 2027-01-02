#!/usr/bin/env python3
"""Check a single-host threaded benchmark allocation before running any builds."""
import argparse
import json
import os
from pathlib import Path
import re
import socket


def count(value, name):
    if not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def require_aliases(env, *keys):
    values = {env[key] for key in keys if key in env}
    if len(values) != 1 or "" in values:
        raise ValueError(f"missing or contradictory {'/'.join(keys)}")
    return values.pop()


def check_host(node, host):
    """Allow a short name and its FQDN. Reject lists, ranges and other hosts."""
    node = node.lower().rstrip(".")
    host = host.lower().rstrip(".")
    if not re.fullmatch(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*", node):
        raise ValueError(f"expected a single node, got {node!r}")
    if node != host and ("." in node and "." in host or
                         node.split(".")[0] != host.split(".")[0]):
        raise ValueError(f"allocated node {node} differs from running host {host}")


def allocation(env, host, affinity, expect, local=None):
    """Read scheduler evidence only. A local run never acquires a scheduler ID."""
    n = count(expect, "--expect")
    if n > affinity:
        raise ValueError(f"requested {n} threads exceed CPU affinity ({affinity})")
    exclude = env.get("EXCLUDE_HOST", "").strip().lower()
    for value in (host, *(env.get(k, "") for k in (
            "HOSTNAME", "SLURMD_NODENAME", "SLURM_JOB_PARTITION", "SLURM_CLUSTER_NAME",
            "SLURM_NODELIST", "SLURM_JOB_NODELIST", "SLURM_STEP_NODELIST", "QUEUE"))):
        if exclude and exclude in value.lower():
            raise ValueError("excluded host, partition or queue")
    slurm = any(k.startswith(("SLURM_", "SLURMD_")) for k in env)
    sge = any(k in env for k in (
        "JOB_ID", "PE_HOSTFILE", "NSLOTS", "SGE_TASK_ID", "SGE_JOB_SPOOL_DIR", "NHOSTS"))
    if slurm and sge:
        raise ValueError("mixed Slurm and SGE environment")
    if any(k in env for k in ("PBS_JOBID", "LSB_JOBID", "COBALT_JOBID")):
        raise ValueError("unsupported scheduler")
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        if key in env and count(env[key], key) != 1:
            raise ValueError("only one process is supported")
    job = array = task = None
    if local is not None:
        if slurm or sge:
            raise ValueError("--local is forbidden inside a scheduler allocation")
        scheduler = "local"
        slots = count(local, "--local")
    elif slurm:
        scheduler = "slurm"
        job = require_aliases(env, "SLURM_JOB_ID", "SLURM_JOBID")
        count(job, "SLURM_JOB_ID")
        for keys in (("SLURM_JOB_NUM_NODES", "SLURM_NNODES"),
                     ("SLURM_NTASKS", "SLURM_NPROCS")):
            if require_aliases(env, *keys) != "1":
                raise ValueError("Slurm requires one node and one task")
        for key in ("SLURM_STEP_NUM_NODES", "SLURM_STEP_NUM_TASKS", "SLURM_NTASKS_PER_NODE",
                    "SLURM_TASKS_PER_NODE", "SLURM_STEP_TASKS_PER_NODE"):
            if key in env and env[key] not in ("1", "1(x1)"):
                raise ValueError(f"unexpected {key} for a single task")
        nodes = [env[k] for k in ("SLURM_JOB_NODELIST", "SLURM_NODELIST",
                                  "SLURM_STEP_NODELIST", "SLURMD_NODENAME") if k in env]
        if not nodes:
            raise ValueError("missing allocated Slurm node")
        for node in nodes:
            check_host(node, host)
        slots = count(env.get("SLURM_CPUS_PER_TASK"), "SLURM_CPUS_PER_TASK")
        for key in ("SLURM_JOB_CPUS_PER_NODE", "SLURM_CPUS_ON_NODE"):
            if key in env and count(env[key].removesuffix("(x1)"), key) < slots:
                raise ValueError(f"{key} is below SLURM_CPUS_PER_TASK")
        if "SLURM_ARRAY_JOB_ID" in env or "SLURM_ARRAY_TASK_ID" in env:
            array, task = env.get("SLURM_ARRAY_JOB_ID"), env.get("SLURM_ARRAY_TASK_ID")
            count(array, "SLURM_ARRAY_JOB_ID")
            if not re.fullmatch(r"[0-9]+", task or ""):
                raise ValueError("invalid SLURM_ARRAY_TASK_ID")
    elif sge:
        scheduler = "sge"
        job = require_aliases(env, "JOB_ID")
        count(job, "JOB_ID")
        slots = count(env.get("NSLOTS"), "NSLOTS")
        if env.get("NHOSTS", "1") != "1":
            raise ValueError("SGE requires one host")
        hostfile = Path(require_aliases(env, "PE_HOSTFILE"))
        if not hostfile.is_file():
            raise ValueError("missing SGE PE_HOSTFILE")
        total = 0
        for line in hostfile.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 2 or (exclude and exclude in line.lower()):
                raise ValueError("invalid SGE host allocation or excluded host")
            check_host(fields[0], host)
            total += count(fields[1], "hostfile slots")
        if total != slots:
            raise ValueError("SGE hostfile slot total differs from NSLOTS")
        if env.get("SGE_TASK_ID", "undefined") != "undefined":
            task = env["SGE_TASK_ID"]
            count(task, "SGE_TASK_ID")
            array = job
    else:
        raise ValueError("no scheduler allocation, use --local N for an explicit local run")
    if slots != n:
        raise ValueError(f"{scheduler} supplied {slots} threads, expected {n}")
    return dict(scheduler=scheduler, job_id=job, threads=n, host=host,
                array_job_id=array, array_task_id=task, affinity_cpus=affinity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=int)
    parser.add_argument("--expect", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        record = allocation(os.environ, socket.gethostname(), len(os.sched_getaffinity(0)),
                            args.expect, args.local)
        with args.out.open("x") as stream:
            json.dump(record, stream, sort_keys=True)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
