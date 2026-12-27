"""Run one private, real, matched GPU comparison inside a Slurm allocation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

from stage import ARMS, SOURCES, build


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_trace(path, arm, precision):
    # Every invocation must reach the requested GPU path. Do not compare
    # formatted scores in lieu of the CUDA API's full FP32 outputs.
    calls = []
    with path.open("rb") as f:
        while header := f.readline(512):
            name, elapsed, uuid, sm, *fields = header.decode("ascii").split()
            dtype, dim, n, tokens, tiles, width, graph, mean, tok, length = map(int, fields)
            ms = float(elapsed)
            if (len(uuid) != 32 or int(uuid, 16) <= 0 or int(sm) < 80
                    or name != arm or dtype != {"fp16": 16, "bf16": 17}[precision]
                    or dim not in (64, 128) or not math.isfinite(ms) or ms <= 0
                    or min(n, tokens, tiles, width, length) <= 0
                    or any(v not in (0, 1) for v in (mean, tok, graph))
                    or length != (mean*n + tok*tokens)*width*4):
                raise ValueError("invalid CUDA trace or backend mismatch")
            h = hashlib.sha256()
            remaining = length
            while remaining:
                chunk = f.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("truncated raw tensor")
                h.update(chunk)
                remaining -= len(chunk)
            calls.append(dict(layout=[uuid, sm, *fields], sha256=h.hexdigest(), ms=ms))
    if not calls:
        raise ValueError("no CUDA calls, possible cache hit or CPU fallback")
    return calls


def trial(root, tool, binary, weights, data, precision, arm):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        wd = Path(tmp)
        work = wd/"work"
        work.mkdir()
        trace = wd/"trace"
        env = os.environ.copy()
        env["FB_AB_TRACE"] = str(trace)
        env[tool.upper()+"_CUDA_LIB"] = str(root/(arm+".so"))
        flags = (["embed", "--prott5-weights", str(weights)] if tool == "catapro"
                 else ["--embed-only", "--esm2-weights", str(weights)])
        args = [binary, *flags, "-i", data, "-o", "result.npy" if tool == "catapro"
                else "result.bin", "--device", "cuda", "--precision", precision, "--threads", "1"]
        start = time.perf_counter_ns()
        p = subprocess.run(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=1800)
        wall = (time.perf_counter_ns()-start)/1e6
        if p.returncode:
            raise RuntimeError(f"{arm} exited {p.returncode}, no speedup. {p.stderr[-512:]!r}")
        calls = read_trace(trace, arm, precision)
        files = {}
        for path in sorted(work.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("unexpected file type")
            files[str(path.relative_to(work))] = (
                path.stat().st_mode, path.stat().st_size if path.is_file() else 0,
                digest(path) if path.is_file() else None)
        target = work/("result.npy" if tool == "catapro" else "result.bin")
        if not target.is_file() or not target.stat().st_size:
            raise ValueError("missing output")
        return dict(calls=calls, files=files, wall_ms=wall, device_ms=sum(t["ms"] for t in calls),
                    stdout=hashlib.sha256(p.stdout).hexdigest(),
                    stderr=hashlib.sha256(p.stderr).hexdigest())


def compare(base, candidate):
    if base["files"] != candidate["files"] or base["stdout"] != candidate["stdout"]:
        raise ValueError("file or stdout mismatch, no speedup")
    if len(base["calls"]) != len(candidate["calls"]):
        raise ValueError("encoder call count mismatch")
    for i, (a, b) in enumerate(zip(base["calls"], candidate["calls"])):
        if a["layout"] != b["layout"] or a["sha256"] != b["sha256"]:
            raise ValueError(f"raw CUDA output or layout mismatch at encoder call {i}")
    return base["stderr"] == candidate["stderr"]


def summarize(rows, strict, attention=False):
    if len(rows) < 6 or len(rows) % 2:
        raise ValueError("need at least six balanced pairs")
    for i, pair in enumerate(rows):
        if tuple(pair) != (("wmma", "ptx") if i%2 == 0 else ("ptx", "wmma")):
            raise ValueError("unbalanced order")
        for arm in pair:
            strict &= compare(rows[0]["wmma"], pair[arm])
    def metric(key):
        med = {arm: statistics.median(r[arm][key] for r in rows) for arm in ("wmma", "ptx")}
        med["paired_speedup"] = statistics.median(r["wmma"][key]/r["ptx"][key] for r in rows)
        return med
    return dict(raw_cuda_and_files_exact=True, strict_streams_exact=strict,
                encoder_cuda_event_ms=None if attention else metric("device_ms"),
                attention_cuda_event_ms=metric("device_ms") if attention else None,
                instrumented_wall_ms=metric("wall_ms") if strict and not attention else None)


def allocation():
    env = os.environ
    keys = ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_JOB_PARTITION", "CUDA_VISIBLE_DEVICES")
    info = {k: env.get(k, "") for k in keys}
    info["host"] = platform.node()
    if (not all(info.values()) or not info["SLURM_JOB_ID"].isdigit()
            or "puma" in str(info).lower() or "," in info["CUDA_VISIBLE_DEVICES"]):
        raise ValueError("requires one visible GPU in a non-Puma Slurm job")
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tool", choices=SOURCES)
    p.add_argument("binary", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("fasta", type=Path)
    p.add_argument("--source", required=True, help="private dataset and release identifier")
    p.add_argument("--sm", type=int, required=True)
    p.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--attention-only", action="store_true", help="time eager attention launches only")
    p.add_argument("--pairs", type=int, default=6)
    a = p.parse_args()
    if a.pairs < 6 or a.pairs % 2 or not a.source.strip():
        p.error("require an even number of pairs >=6 and a dataset source")
    info = allocation()
    paths = [p.resolve(strict=True) for p in (a.binary, a.weights, a.fasta)]
    hashes = [digest(p) for p in paths]
    info.update(tool=a.tool, source=a.source, sha256=dict(zip(("cli","weights","fasta"), hashes)),
                precision=a.precision, sm=a.sm, cuda_source_blob=SOURCES[a.tool][1],
                fasta_bytes=a.fasta.stat().st_size,
                nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip())
    info["gpu_inventory"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True).splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        build(a.tool, root, a.sm, a.attention_only)
        info["libraries"] = {arm: digest(root/(arm+".so")) for arm in ARMS}
        def run(arm):
            return trial(root, a.tool, *paths, a.precision, arm)
        base = run("wmma")
        strict = compare(base, run("audit"))
        strict &= compare(base, run("ptx"))
        rows = []
        for i in range(a.pairs):
            pair = {}
            for arm in (("wmma", "ptx") if i%2 == 0 else ("ptx", "wmma")):
                pair[arm] = run(arm)
                strict &= compare(base, pair[arm])
            rows.append(pair)
        if hashes != [digest(p) for p in paths]:
            raise ValueError("binary, model or fixture changed")
        print(json.dumps(dict(info, **summarize(rows, strict, a.attention_only), samples=rows), allow_nan=False))


if __name__ == "__main__":
    main()
