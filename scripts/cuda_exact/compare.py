"""Build the opt-in probe and compare fresh encoder processes on local inputs."""
import argparse
from diagnose import inspect
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MARK = re.compile(r"^fastbio_lt tuned=(\d) graph=(\d) checked=(\d+) ms=(\S+)$", re.M)


def eligible(excluded, host, env):
    names = [host] + [env.get(k, "") for k in ("SLURM_JOB_PARTITION", "SLURMD_NODENAME",
                                               "SLURM_JOB_NODELIST", "SLURM_NODELIST")]
    return bool(excluded.strip()) and not any(excluded.strip().lower() in n.lower() for n in names)


def device(log, arch):
    seen = set(re.findall(r"^fastbio_lt sm=(\d+) (pci=\S+ uuid=[a-f0-9]{32} runtime=\d+ driver=\d+ gpu=.+)$",
                          log, re.M))
    if len(seen) != 1:
        raise ValueError("missing or ambiguous device identity")
    sm, identity = seen.pop()
    if arch not in ("sm_" + sm, "sm_" + sm + "a"):
        raise ValueError("architecture mismatch")
    return identity


def decode(log, tuned, graph):
    rows = MARK.findall(log)
    if not rows or "encoder byte mismatch" in log:
        raise ValueError("missing encoder receipt or failed audit")
    if tuned and len(re.findall(r"^exact_tune tag=\S+ winner=", log, re.M)) < 4:
        raise ValueError("missing algorithm selections")
    samples, checked = [], []
    for arm, captured, size, ms in rows:
        if (int(arm), int(captured)) != (tuned, graph) or int(size) <= 0:
            raise ValueError("unexpected backend or empty audit")
        if not math.isfinite(float(ms)) or float(ms) <= 0:
            raise ValueError("invalid event timing")
        samples.append(float(ms))
        checked.append(int(size))
    return dict(checked=checked, samples_ms=samples, sum_ms=sum(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("catapro", "squidly"))
    for name in ("cli", "input", "weights", "tune-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arch", required=True, help="native architecture, e.g. sm_90")
    parser.add_argument("--precision", default="fp16", choices=("fp16", "bf16", "tf32", "fp32"))
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--algos", choices=("8", "16"), default="16")
    parser.add_argument("--exclude-node", required=True, help="excluded host or partition substring")
    parser.add_argument("--fixed-first", action="store_true", help="diagnostic only: force heuristic zero in every arm")
    args = parser.parse_args()
    if not eligible(args.exclude_node, socket.gethostname(), os.environ):
        parser.error("excluded host or partition")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cat = args.tool == "catapro"
    name = args.tool.upper()
    src = ROOT / "tools" / (args.tool + "-fast") / "csrc"
    src /= "catapro_cuda.cu" if cat else "esm2_cuda.cu"
    library = out / "probe.so"
    compiler = os.environ.get("NVCC", "nvcc")
    subprocess.run([compiler, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
                    "-arch=" + args.arch, "-DFASTBIO_EXACT_TUNE", "-I", args.tune_dir,
                    "-I", Path(__file__).resolve().parent, src, "-lcublasLt", "-lcudart",
                    "-o", library], check=True)

    env = dict(os.environ, CUDA_EXACT_ALGOS=args.algos, CUDA_EXACT_TUNE="1")
    env["FASTBIO_EXACT_FIXED_FIRST"] = str(int(args.fixed_first))
    env[name + "_CUDA_LIB"] = str(library)
    env.pop(name + "_DISABLE_GRAPHS", None)
    if args.no_graphs:
        env[name + "_DISABLE_GRAPHS"] = "1"
    entry = ["embed", "--prott5-weights"] if cat else ["--embed-only", "--esm2-weights"]
    cmd = [args.cli.resolve(), *entry, args.weights, "--device", "cuda",
           "--precision", args.precision, "-i", args.input]
    rows = []
    for i, tuned in enumerate((0, 1, 1, 0)):
        result = out / (str(i) + (".npy" if cat else ".bin"))
        log = out / f"{i}.log"
        env["FASTBIO_EXACT_CONTROL"] = str(1 - tuned)
        with log.open("x") as stream:
            start = time.monotonic()
            subprocess.run([*cmd, "-o", result], env=env, stderr=stream, check=True)
            elapsed = time.monotonic() - start
        raw = log.read_text()
        row = decode(raw, tuned, int(not args.no_graphs))
        row["device"] = device(raw, args.arch)
        if not result.stat().st_size:
            raise ValueError("empty encoder output")
        rows.append(dict(row, tuned=tuned, audit_process_s=elapsed))
    # Retain both stock repeats even if an earlier file differs.
    evidence = inspect(out)
    (out / "comparison.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if len(evidence["evidence"]) != 4 or not evidence["control_repeat_available"]:
        raise ValueError("missing replay output")
    for record in evidence["evidence"].values():
        plans = record["incumbent"]
        if (len(plans) < 4 or len(plans) != len(record["natural"]) or
                any(not p.endswith(f"fixed={int(args.fixed_first)}") for p in plans)):
            raise ValueError("missing plan diagnostics or unexpected fixed mode")
    for item in evidence["comparisons"]:
        if not item["same_device"] or not item["same_batches"] or item["file_diff"] is not None:
            raise ValueError(f"replay rejected: {item}")
    if args.fixed_first:
        if any(not c["same_incumbents"] for c in evidence["comparisons"]):
            raise ValueError("heuristic zero varies across processes")
        print("Heuristic-zero diagnostic only. See comparison.json")
        return
    paired = [rows[a]["sum_ms"] / rows[b]["sum_ms"] for a, b in ((0, 1), (3, 2))]
    report = dict(tool=args.tool, precision=args.precision, graph=not args.no_graphs,
                  arch=args.arch, job=os.getenv("SLURM_JOB_ID"), exact=True, runs=rows,
                  encoder_paired_speedup=statistics.median(paired))
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
